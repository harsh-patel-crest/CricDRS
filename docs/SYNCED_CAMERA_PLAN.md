# CricDRS pilot for two synchronized cameras

**Recommendation** — put the leg-side camera in line with the striker’s popping crease. Frame it wide enough to see the last part of the flight, the batter and the keeper. Start with one replay that lets an umpire step through both originals together. Then test whether side-view timing helps the main tracker follow the ball after the bounce.

This is a proposal. Today the API accepts one video and the side-on run-out review runs separately. No confirmed same-delivery pair was identified in the local samples. The expected gains below need field testing.

## Why start at the striker’s end?

In one [saved batch of 183 clips](../test-fulltrack-video-clips/tested-clips/review-nc7h8ptd/results.json), the recorded processing stages were as follows.

| Stage | Clips | What a striker-side camera could change |
|---|---:|---|
| Post-bounce flight | 82 | 55 estimated and 27 unavailable. In 67 of the 82, the tracker found no supported post-bounce chain even after crop retries. Test whether the ball stays visible from the side. |
| Incoming flight | 48 | Helps only inside the shared field of view. Preserve main-camera work on release and incoming tracking. |
| Calibration | 40 | A side replay can still be useful. It cannot supply missing main-camera landmarks by itself. |
| Complete | 13 | Four tracked and nine recovered. Use successful deliveries as controls to detect regressions. |

The report flags repeated frames in 113 clips. All 183 LBW decisions were withheld and delivery legality was unknown throughout. These are historical pipeline outcomes, not ground truth or an estimate of how many decisions another camera would resolve. The largest measurable opportunity is better evidence after the bounce.

## First recording session

| Main camera behind the bowler | Side camera on the leg side |
|---|---|
| Center the stumps. Keep both wickets, crease markings, release and approach visible where possible. | Place the lens on the extension of the striker’s popping crease. Keep the painted line, ground, bat toe, both feet, pads, bails and keeper visible. |
| Keep the camera fixed and retain the original field of view. | Start in landscape. Include roughly the last 5–7 m of pitch if resolution permits. Check whether the ball and bail gap remain visible at full resolution. Try a tighter view for crease drills. |

1. Label the delivery, physical ends, striker’s hand and actual camera side. Update the mapping after changes of end or hand. Record pitch length and camera settings. Film a reference with measured ground marks and upright targets at known heights before moving either camera.
2. Start with original 1080p60 video in good light. Trial true 120 fps if available. Inspect a fast delivery for blur and lost detail. Keep original files and synchronization metadata. Avoid mid-delivery zoom, cuts, speed changes and message-app exports.
3. Keep a shared visible timing signal in both recordings near the start and end of each take. Reserve an independent signal inside the take to check the alignment. Preserve these markers or the original time offsets when trimming. If the capture system supplies a shared clock, validate it with the same checks.
4. Record through the end of the play. For an initial manual comparison, run the main clip with `--review auto` and the side with `--review runout` only for relevant crease events. Inspect original footage for everything else. Generated slow-motion replays have their own playback schedules.

**Capture trade-off** — a tight crease view can resolve bat grounding but miss the bounce or catch. A striker-side setup usually misses the bowler’s foot plant. If oversteps are a priority, move the side camera to the bowling crease for those drills or add a dedicated view.

## Feature priorities

| Feature | What to add | When to withhold a conclusion |
|---|---|---|
| Replay and Zoom | Step through original frames together. Add bookmarks for bounce, crease passage, possible contact and wicket break. Show both source frame numbers, time difference and which angle supplied the cue. | Label a swing-only zoom as approximate. Leave a blank panel outside the overlap. |
| Run-out and future stumping | Reuse side-view wicket detection and inspect bat, feet and ground in that same view at the break. Main shows runner identity, attempted run and keeper or fielder involvement. | Hidden ground contact, an ambiguous break or the wrong end remains unresolved. A run-out estimate alone cannot establish stumping. |
| LBW and ball tracking | Use side observations to narrow bounce and contact windows, then search the main image again for the ball. With calibration, test impact distance from the wicket and bounce height against the current fit. Main remains the primary line view. | Preserve LBW checks for legality, batter hand, shot where relevant, reviewed contact frame and pad-first evidence. Overlapping bat and pad windows stay ambiguous. |
| Wide | Use side footage to identify when the ball crosses the crease and whether it touched the striker. Compare main-view lateral position and reach at that time. | Keep the selected profile and its evidence checks. A crossing time alone cannot establish width or reach. |
| Bowled | Compare main ball approach and stump motion with the side view of bail separation and possible keeper contact. | A wicket moving does not identify the cause. Preserve the reviewed wicket-event requirement. |
| Future caught-behind and height review | Follow the ball past the blade to the keeper and inspect carry. Test height at a defined plane using a measured upright reference and batter measurements. | Missing edge, catch control, height reference or applicable playing conditions leaves the review open. |

## Implementation sequence

### 1. Pair and replay

- Keep `video` as the main input to `POST /jobs`. Propose optional `side_video`, delivery ID, side end, separate capture rates and sync metadata. Mirror this in `run_auto.py` with an optional `--side-video` for one delivery. Use an explicit pairing manifest for batches. Never pair by file sort order.
- Keep `run_auto.assess` for the main path. Wrap it with a paired job that can also operate when main tracking is unavailable. Save separate source hashes using `drs_core/bundle.py`, original frame indices, clock source, capture settings and overlap in a new `pair.json`. Use role-specific artifact names even when phones produce identical filenames.
- Reuse the timing logic in `drs_core/physics_drs.py` for distinct exposures. Retain each source’s presentation timestamps separately. Map the source indices returned by `drs_core/runout.py` through this timeline. Its current `video_time_s` uses frame index divided by nominal FPS.
- Use the main clock as reference. Fit `main_time = scale × side_time + offset` from shared events or use supplied timing. Report the residual on unused markers and the local gaps between exposures. Check for drift, drops, duplicated frames, edits and slow-motion exports. Provide independent playback when alignment is unknown. With rough sync allow linked inspection only and label the uncertainty.
- Generate a split-screen replay and paired stills from the originals. For example, if a side event maps to 1.010 s and the main camera has exposures at 1.000 and 1.033 s, show both neighbouring frames. Neither is automatically a reviewed impact frame.
- In `api.py`, validate and clean up both uploads. The current 2 GiB decoded limit fits about 345 full-HD BGR frames per clip, roughly 5.75 seconds at 60 fps or 2.88 seconds at 120 fps. Keep longer originals for field review. Process bounded windows sequentially and stream replay frames to avoid keeping two entire clips in memory.

**Acceptance check** — identical single-camera behavior without the second file. A bad side file, mismatched delivery or missing overlap gives a clear reason and preserves the valid main result. A failed main track still permits a side review. Check 30/60 and 60/120 fps pairs, uneven timestamps, duplicates, offset, drift and swapped files.

### 2. Share evidence across views

Store each cue with its event type, camera, source frame range, time interval on the common clock, uncertainty, visibility, detector or reviewer and any conflicting evidence. Keep raw observations, model estimates and reviewer-confirmed facts distinct.

1. Extract side wicket cues from `drs_core/runout.py` without applying the run-out decision to every delivery. Start side ball, bounce and contact marks manually on the pilot set to measure their potential before training detectors.
2. Use mapped intervals to target Zoom and ball recovery in the main view. Count only actual distinct detections. Keep the original result and a separate assisted result so differences are inspectable.
3. Test a side bounce interval and calibrated contact depth against the existing `observed_bounce_time` and `contact_constraint` logic in `drs_core/physics_drs.py` and `interception.py`. Extend weighting to include timing and calibration uncertainty. Do not pass an automatic cue into `--contact-frame` or `--first-contact`.
4. Attach corroboration and conflicts beside `delivery_evidence` for Wide and Bowled. Retain current decision checks. If plausible timing shifts reverse the order of two events, report the order as unresolved.

### 3. Test a joint 3D fit only after the pilot

Calibrate each lens and camera pose independently in the same pitch coordinates. Use measured points spread across the pitch and above ground. Verify on withheld ground and height targets. The main two-wicket calibration cannot be assumed to work on a side crop. A ground-plane mapping alone cannot locate an airborne ball.

Fit one continuous trajectory to both sets of ball pixels at their actual exposure times. Weight each observation by detector, calibration and timing uncertainty. Reject inconsistent ball matches and check the projected path against each camera separately. Keep extrapolated wicket positions separate from measured ball positions.

At 25 m/s, 4 ms of clock error represents 10 cm of travel. A 5 cm along-path timing budget allows at most 2 ms before other errors. This is an illustrative calculation, not a release threshold. Test sensitivity to sync error, motion blur and rolling shutter. If a plausible perturbation changes the decision, retain the evidence and withhold the assisted call.

## Pilot and decision to proceed

Run **30 paired drills across three setups**, with a mix of both hands and lighting conditions. Include ten clear bounce and pass-through deliveries, ten bat/pad or occluded approaches including misses, and ten crease or wicket events including intact wickets and close returns. Vary the framing across setups. Review the first few recordings on site before collecting the rest.

Compare main-only, side-only where applicable and assisted results on the **same deliveries**. Use independent frame annotations, measured bounce marks and a reference recording where available. For projection checks, use unobstructed balls that actually reach the wicket plane. Record unobservable cases separately. Reserve one setup for a fresh comparison.

| Question | Record per setup and overall |
|---|---|
| Are the clips usable together? | Valid pairs, overlap, distinct exposures, median and worst held-out sync error in ms, visible events by camera |
| Does the second view help review? | Time to review, correct bookmarks, newly resolved cases, disagreements and previously correct results lost |
| Does tracking improve? | Supported post-bounce observations, full tracks, bounce and contact timing error, measured depth and wicket-plane errors where reference data exist |
| Is automation justified? | Correct, wrong, withheld and failed outcomes by feature, including false OUTs and false extras, plus processing time and peak memory |

**Decision after the pilot** — keep linked replay if it helps reviewers. Prioritize assisted recovery if the side camera consistently sees a ball lost by the main camera. If it mostly shows the crease, invest in wicket and grounding review first. Advance joint fitting only if time and geometry checks meet the measurement budget and improve held-out errors. Thirty drills can guide investment but cannot qualify automatic decisions for match use.

The [existing roadmap, section 7.3](CricDRS_Implementation_Plan.md#73-how-to-add-the-future-side-camera) budgets 5–14 engineering days for pairing and linked playback, another 9–25 for independent evidence and 14–40 more for joint fitting. Re-estimate after the first recording session, especially if streaming or capture changes are required.
