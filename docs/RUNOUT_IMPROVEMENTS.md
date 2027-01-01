# Run-out detection and replay roadmap

The target is broadcast, club, phone, indoor and box cricket, including ordinary
bails, LED wickets and flexible plastic wickets without bails. Current automatic
calls are experimental and require a continuous side view of the relevant end.

## What ships today

1. OpenCV proposes narrow uprights and checks neighbouring distinct frames for
   a change. This keeps CPU inference focused on likely event windows.
2. The existing `calibration.tflite` predicts 12 landmarks, a base and top for
   each of three stumps at each end. Require at least two nearby top predictions
   from the same end in two pictures. A pole that fails this check cannot
   trigger an automatic call. Retry weak detections at two local crop sizes.
3. Select one event using the evidence below. Record source indices, keypoints
   and supporting observations in `reviews.runout.evidence`. A later picture
   can confirm a change without moving the replay freeze to that later time.
4. For a model-supported event, estimate the wicket-side edge of the paint
   from long line segments. Track one bright elongated blade moving toward
   the wicket in three distinct pictures ending at the event. Compare the toe
   and a possible ground point below it with the paint at each corresponding
   image row. Positive margins in `bat_track` indicate the wicket side.
5. Show the estimated call only on the final hold. Keep the source aspect
   ratio, slow motion, forward and reverse steps and a clean PNG. Use a manual
   frame and reviewed decision when independent review resolves an ambiguity.

| Wicket | Timing cue | Corroboration |
| --- | --- | --- |
| Ordinary bails | First visible gap above the seat | Seat changes and a detached piece moves farther away in the next distinct picture |
| LED | First sustained flash distributed along the shaft | In auto mode, nearby separation at the same wicket is required for a call. Light alone can time a replay |
| Flexible plastic without bails | First visible ball contact under the chosen local rule | The selected ball model detects an approaching ball outside the shaft and then overlapping it. TFLite confirms the tops spread on the next picture |

When the ball contacts a rigid target without visible movement, the current
detector can miss it. A single camera cannot establish contact from overlap
alone. For ordinary wickets, keep ball arrival separate from bail removal.
Where the equipment type is known, set `--wicket-mode` explicitly.

An estimated **OUT** requires a consistently short bat approaching the line.
For **NOT OUT**, require the toe and estimated contact point clearly beyond
the edge in two pictures with a small apparent gap below the blade. Otherwise
show **INCONCLUSIVE**. A dark patch can be turf or a shadow. The system cannot
verify the bat is held, a foot or hand is already safe, the runner grounded
earlier, or the wicket was broken fairly. A missing model permits timing
assistance only. With no unique timing cue, request a manual frame.

## Tracking and recovery

Match uprights through four distinct pictures. Background optical flow and
a robust affine fit estimate camera pan, rotation and zoom between neighbours.
When the fit lacks support across the frame, use local position and size
matching. A user-supplied fixed box stays in source coordinates.

For each candidate, run the original TFLite model on the main view first.
On a miss, try regions scaled to the current shaft height and map predictions
back to the original pixels. Preserve the same keypoint score threshold.
Allow one missed impact only if the same end has two earlier detections and
a fresh detection after the event. At least one returning shaft must align
with the predicted wicket. If the upright outline disappears on the flash,
measure light in the projected box. A projected box alone cannot create a flash.

For a delayed LED bail, require overlapping wicket tracks and sustained light
to link a gap outside the usual timing window. A glowing end-on bail can
look round. Require a luminous core on two distinct pictures, a changed
seat and increasing separation in that case.

Each entry under `reviews.runout.evidence` includes the observed track and
adjacent camera transforms. A null transform means no compensation was used.
For model-checked events, `keypoints` records the inference view and source
coordinates. On recovery, `predicted_box` and `reacquired_on` describe the
bridged picture and the next observation. The selected time remains the
first event picture. Reacquiring the wicket cannot establish bat grounding.

## Next models to compare

| Approach | What it would add | Main risk to test |
| --- | --- | --- |
| Current TFLite pipeline as baseline | Measure the contribution of tracking and regional retries | The calibration model was designed for a view down the pitch. Side views can merge all three shafts |
| Fine-tuned object detector | Find all wicket boxes directly, including ones missed by upright proposals | A box provides little information about individual bail movement |
| Custom six-point pose model | Predict left, middle and right base and top per wicket, with visibility flags | In profile, hidden points need explicit visibility labels |
| Instance segmentation | Separate the blade, paint, gloves, ball and bails where enough pixels exist | Small bails and motion blur make accurate mask labels expensive |
| Short video classifier | Score intact, struck, separating, removed and obscured states across a stabilized crop | The model could learn broadcasting graphics or a particular venue |

Start by comparing the existing pipeline against a small detector and a
[YOLO26s pose model](https://docs.ultralytics.com/tasks/pose/) trained on the
same shots. Retain a source-resolution crop around each tracked wicket.
Associate tracks by location, scale and motion relative to the pitch. Reset
on camera cuts. If both ends appear, choose the one approached by the ball
and runner, or withhold the call. Benchmark CPU latency before deciding on
an export format. Keep model loading local and record model versions.

## Data and evaluation plan

- Start with 2,000–5,000 diverse annotated frames spanning independent matches.
  Include several seconds of video around each event. Split by match and
  venue before extracting training frames to avoid near-duplicate leakage.
- Label wicket boxes, six points and visibility, type, bail seats, moving
  bails, ball, bat toe, hands, feet and the wicket-side edge of the crease.
  Mark first contact, flash, separation, complete removal, earlier grounding
  and the first and last plausible event frames when ambiguous.
- Include white, wood, black, painted and LED stumps, different balls, worn
  paint, shadows, floodlights, phone rotation, compression, slow motion and
  camera movement. Add negatives such as fence posts, pads, advertising,
  red balls passing an intact wicket, missed throws and fielders blocking it.
- Possible starting collections include [Tausif Khan](https://universe.roboflow.com/tausif-khan-pmhnj/stumps-detection-y5xxt),
  [Jignesh](https://universe.roboflow.com/jignesh-workspace/cricket-object-detection-qnjwo),
  [FAST NUCES](https://universe.roboflow.com/fast-nuces-9dpr4/stumps-detection)
  and [Ronith](https://universe.roboflow.com/ronith/cricket-work).
  Verify licensing, label quality, duplicates and redistribution rights
  before use. Collect dedicated side-on event sequences for timing labels.
- Measure wicket recall, false locks per clip, landmark error relative to
  stump height, event error in distinct frames, false OUT and false NOT OUT,
  abstention rate, memory and CPU time. Report results separately by footage
  type. Require independent review of close calls, especially when a single
  frame changes the result.

## Local regression cases

| Clip | Expected event, zero-based | Current estimate |
| --- | --- | --- |
| `samples/runout-v1.mp4` | LED 83, visible bail gap 84, next distinct confirmation 86 | OUT |
| `samples/runout-v2.mp4` | Ball outside 5, contact 6, spreading tops 7 | OUT |
| `samples/runout-v3.mp4` | LED 24, reacquired 28, visible gap 31 confirmed 33 | INCONCLUSIVE because the bat is outside the impact picture |

These are regression observations from three clips. Add independently reviewed
safe runs, raised bats, feet arriving first and inconclusive footage before
using decision accuracy as a release criterion. Keep all sample-specific
frame numbers out of inference code.
