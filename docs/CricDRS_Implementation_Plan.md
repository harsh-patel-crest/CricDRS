# CricDRS feature-by-feature development plan

**Objective** — automate every decision that the current main umpire camera can support reliably. Add a side camera later for hidden geometry and close timing. An automatic answer requires no per-ball input. If a necessary fact is invisible, return **NO CALL** with the missing evidence and the best available replay.

**Time estimates** are remaining engineering person-days (PD) for one developer familiar with Python and computer vision. Five focused days equal one workweek. They include feature coding and component tests. Field collection, independent labels and shared integration are budgeted separately in §7. There is no confirmed staffing or deadline.

## 1. LBW — how much is done and what is left?

**Status — a working single-camera tracking and replay prototype with conditional LBW logic. Unattended LBW decisions are unfinished.** The team can move on to other features while closing specific gaps. The code does not justify a percentage for match accuracy or overall completion.

| LBW deliverable | Status today | Work left |
|---|---|---|
| 1. Delivery file and batch input | Implemented | Add per-delivery metadata and results for the other features. |
| 2. Stump and crease calibration | Implemented with recovery | Measure failure by angle, cropping, zoom and hidden landmarks. |
| 3. Ball detection and tracking | Implemented with trained weights | Quantify missed balls, false tracks and post-bounce gaps against labels. |
| 4. Bounce and 3D trajectory | Implemented for supported bounced flights | Validate true bounce location and projection on withheld continuations. Extend to full tosses. |
| 5. 3D replay and zoom | Implemented as renderers | Connect original, zoom and trajectory in one review. Keep replay labels consistent with the actual decision. |
| 6. Bat, pad and interception timing | Partial | Candidates exist. Confirm order, non-pad body impacts, simultaneous contact, glove and exact time bounds. |
| 7. LBW rules | Partial | Rule checks exist for reviewed facts. Automate supported inputs and separate independent exclusions from projection. |
| 8. Fully automatic eligibility | Missing as an integrated workflow | Establish hand, material shot intent, first contact and legality from evidence or trusted match context. |
| 9. Independent match validation | Missing from the supplied project | Freeze labelled cases, measure coverage and errors by condition, and qualify each automatic outcome. |

**How much is done?** Five of these nine deliverables have working implementations, two are partial and two are missing as completed workflows. This counts capabilities, not equal-sized tasks. The most difficult remaining work is proving contact order and calibrating decision errors.

**How long?** Allow **23 days of LBW-specific work** or **38 days including the contact component shared with caught behind**. The standalone range is **24–63 days** before common platform work and field qualification. The current-camera target is automatic clear exclusions first. A positive OUT is conditional on all material facts, including no-ball status. Without a view of the bowler’s feet or an authoritative legality signal, many OUT decisions may remain unavailable.

| Remaining LBW task | Days | Completion criterion |
|---|---:|---|
| Build an independent error baseline (L1) | 5 | Report bounce, contact, crossing errors and failure stage for each delivery. |
| Correct the largest reproducible failure (L2) | 7 | Improve held-out performance without admitting weaker evidence. Stop after this cycle and document residual failures. |
| Connect zoom, original frame and reviewed facts (U2) | 3 | A changed contact frame invalidates the old projection. |
| Implement automatic branches (A5) | 8 | Rule fixtures demonstrate exclusions, valid positive path, unknown facts and consistent replay text. |
| Shared contact pipeline (A1, A3) | 15 | Compare current cues against a trained candidate for blade, glove, body and miss. Count this once across LBW and caught behind. |

### What the code actually does

- [run_drs_poc.py](../run_drs_poc.py) connects [metrology](../drs_core/metrology.py), [crease recovery](../drs_core/creases.py), [perception](../drs_core/perception.py), [temporal tracking](../drs_core/temporal_tracking.py) and [physics](../drs_core/physics_drs.py). [run_zoom.py](../run_zoom.py) and [render_replay.py](../render_replay.py) already support separate review output. Keep this work.
- [contact.py](../drs_core/contact.py), [interception.py](../drs_core/interception.py) and [stance.py](../drs_core/stance.py) use blade, shin, motion and stance evidence. [lbw.py](../drs_core/lbw.py) requires reviewed facts for a model OUT, matching impact frame, at least three qualifying post-bounce detections near interception, adequate calibration and bounded uncertainty. A default RHB solver setting cannot establish the batter’s actual hand.
- The current validator can withhold for lack of a full track **before** applying a known exclusion. Add a rule layer above it so, for example, a verified no-ball excludes LBW even if tracking fails. Preserve the existing geometry checks for branches that depend on them.
- [Saved match-v4 analysis](../output/p1/review-uk4o5qwl/results.json) demonstrates the gap. A recovered path still had unknown legality, contact, hand and contact frame. A replay card labelled “umpire’s call” must never override a withheld LBW result. Use one authoritative decision field.

### Research and implementation choices

**Decision logic.** Under [MCC Law 36](https://www.lords.org/getmedia/a4ef9f77-2a25-4f5b-a286-4601f08e6334/Laws-of-Cricket-2017-Code-4th-Edition-%282026%29_5.pdf), check delivery eligibility, pitching if it bounced, first interception of the striker’s person, impact line, genuine attempt where relevant, and projected wicket intersection. A simultaneous bat/body contact counts as bat first. Determine the off side from stance when the ball comes into play. A full toss can qualify. Do not invent a bounce or exclude LBW merely because there is no bounce. Body contact extends beyond pads.

| Option | Technical basis and trade-off | Decision and engineering effort |
|---|---|---|
| Reuse calibrated single-view physics and conditional exclusions | Matches the existing solver. [Ghimire and Mishra](https://doi.org/10.56147/aaiet.2.2.110) explore monocular cricket reconstruction and smoothing. Reduced trajectory jitter alone does not measure true stump-plane error. | **Choose now.** L1/L2/U2/A5, 23 base PD. Preserve conservative uncertainty and a separate review path. |
| Replace weak detections with temporal heatmap proposals | [TrackNet](https://arxiv.org/abs/1907.03698) uses consecutive frames for small, fast objects. Tennis-domain evidence cannot establish cricket performance. BlurBall-style streak labels can handle elongated targets at additional annotation cost. | Optional 12–22 PD for an adapter, cricket fine-tune and comparison. Start only if missed visible balls dominate. No checkpoint substitution into YOLO. |
| Add synchronized geometric constraints | Side-on timing and independent depth can reduce ambiguities. Wrong correspondence, calibration or synchronization can make the result worse. | §7.3, up to 48 base PD shared with other features. Require paired gains before adopting full fusion. |

**Build sequence**

1. Create a failure table for source quality, camera, pre-bounce, bounce, post-bounce, contact, projection and rule inputs. Save frame overlays and actual support counts. Use a measured field grid and untouched pass-through deliveries to evaluate absolute geometry.
2. If calibration dominates, compare fixed lens profiles and joint stump/crease constraints. Detect a scale discontinuity using stationary marks and projected landmark residuals. Re-estimate only from enough independent anchors, otherwise split and withhold metric output. Do not reuse pre-zoom focal length through an optical or digital zoom.
3. If incoming support dominates, inspect the last correct detection and earliest incorrect association. Compare resolution-normalized search bounds, measured time steps and motion-constrained proposals with current tracking. Change one component at a time. A predicted point is never a new observation.
4. Estimate interception as a time bracket. Propagate camera, contact timing and ball-position uncertainty through the forecast. Refit over plausible first-contact frames and camera parameters. Withhold any conclusion that flips within supported bounds. For a full toss, reuse the no-ball height model in §6 only after the unbounced branch passes its own projection tests.
5. Validate hidden-path predictions by truncating unobstructed deliveries **before** the real wicket crossing. Compare forecast with independently measured crossing coordinates. Never train or fit with the hidden continuation. For a real pad strike, the counterfactual future is unobservable. Use proxy trials and mark the residual uncertainty.
6. Run an automatic early exclusion for confirmed no-ball, bat first, simultaneous contact, leg-side pitch or clearly missing wickets as applicable. A positive LBW needs confirmed body-first and every material condition. Outside off with unknown shot intent must abstain. In-line impact does not require the system to classify intent. Unknown hand blocks conclusions that depend on side.

**Acceptance.** Test left/right mirrors, release cropped out, full toss, yorker, inconsistent camera poses, missing bounce, cut, zoom, bat–pad order, pad then bat, body above bail height, projected grazing and clearly missing. Report bounce XY, contact timing, stump X/Z absolute error, uncertainty containment, decision flips, coverage and wrong calls. No estimated-only bundle gets a verdict. Freeze high-risk subgroups after the seven-day L2 fix instead of expanding the sprint.

## 2. Caught behind — how to detect an edge and a completed catch

**Current code.** Zoom, contact hints and audio retiming exist. [zoom_renderer.py](../drs_core/zoom_renderer.py) slows the audio for replay. It does not detect a nick. There is no keeper possession or catch completion module.

**Best solution now.** Use video to locate a potential contact, optional original audio to check the timing, then a separate keeper track to verify the catch. Start without additional hardware. Where the batter hides the keeper, return the contact result alone. Later, try a near-wicket microphone and an unobstructed keeper or side angle.

**Time.** **36 days standalone** (23–63), **21 more days** (13–37) if the LBW contact work is already built. An initial two-window replay plus waveform takes seven days within that estimate. It is a diagnostic milestone.

| Task | Days | Implementation output |
|---|---:|---|
| C1 · Find bat and keeper windows | 3 | Original-frame crops linked to one event timeline. |
| C2 · Extract and align source sound | 4 | Waveform with measured timing error and silent-video fallback. |
| A1 · Label and baseline shared contact | 5 | Blade, pad, glove, miss and uncertain examples with event intervals. |
| A3 · Train and compare contact models | 10 | Small blade/glove detector and temporal contact classifier versus current geometry. |
| A4 · Compare sound and vision | 6 | Matched trials on original, silent, delayed and noisy clips. |
| A8 · Follow carry and keeper control | 8 | Track the ball after the strike, evaluate ground contact and control, then apply catch rules. |

### Research and implementation choices

**Two distinct questions.** Was there a qualifying bat contact and was there a fair completed catch? Under [MCC Laws 5.6, 33 and 36](https://www.lords.org/getmedia/a4ef9f77-2a25-4f5b-a286-4601f08e6334/Laws-of-Cricket-2017-Code-4th-Edition-%282026%29_5.pdf), a hand holding the bat and the relevant glove can qualify. Test prior fielder contact, contact sequence, no ground after the qualifying strike, and control of the ball and the fielder’s own movement. Pad first may matter for LBW and a later bat touch may still matter for a catch. Store a sequence, not one shared contact flag.

| Option | Evidence and limitation | Choice |
|---|---|---|
| Zoom plus separate keeper window | Existing magnifier is useful for identifying frames and reviewing exceptions. A close-up cannot recover an occluded edge. | C1, 3 PD, immediate fallback and label tool. |
| Visual contact and carry tracking | Associate blade, holding glove, pads and ball. Compare uninterrupted motion with a change in velocity localized near equipment. Overlap alone produces false contacts. | A1/A3 shared 15 PD, A8 8 PD. Default for silent recordings. |
| Synchronized audio plus visual evidence | [Khan et al.](https://journals.tubitak.gov.tr/elektrik/vol27/iss6/7/) report 98.3% on their own sounds and 85.7% in real scenarios. The gap argues for field negatives and a separate silent baseline. | C2/A4, 10 PD. Use calibrated onset evidence as corroboration. No acoustic-only catch verdict. |
| Dedicated near-wicket microphone or keeper angle | Shorter acoustic path or visible gloves may resolve otherwise hidden evidence. Adds mounting, calibration and synchronization. | Optional 8–15 PD beyond shared camera work for an instrumented audio trial. Buy only if controlled comparison justifies it. |

**Implementation**

1. Extend input through keeper control and subsequent movement. Save one crop around the bat and one around reception. Search for a continuation after contact separately from the incoming LBW fit. Mark whether a fielder touched the ball before the strike.
2. Track blade heel/toe, both hands, glove attachment, pads and ball across a short window. Use geometry and consecutive observations before a learned classifier. Label bat, holding glove, detached/free glove, person, ground, miss, simultaneous and indeterminate. A detector gap alone cannot prove an edge or miss.
3. Extract original audio with stream offsets. Measure relative A/V delay from known events near the striker. Account for distance and device latency once. A 20 m sound path is roughly 58 ms at an assumed 343 m/s, nearly two frames at 30 fps. A calibration event at the same position already includes propagation. Reject dubbed sound, clipping, severe wind and offsets that span multiple plausible impacts.
4. Compare transient energy and a small spectral-feature classifier with vision alone. Include bat scraping ground, pads together, keeper glove, stumps, speech, applause, simultaneous sounds and edges without a clear spike. Align the candidate sound with the contact interval. An absent spike is weak evidence.
5. Track reception, any bobble, possible turf contact and eventual control. A clean carry requires visible continuity or independently validated evidence through the disputed interval. If gloves hide a low take, save the edge evidence and withhold the catch. A dropped ball after completed control differs from losing control during the catch.

**Acceptance.** Score edge precision/recall on visible and noisy clips, time localization, carry/ground errors and final catch accuracy separately. Test a clean take with no edge, edged but grounded, legal edge with bobble, pad then bat, non-holding glove, no-ball, missing tail and a keeper blocked by the batter. Compare visual-only and audio-assisted results on the same events. Keep audio disabled where it increases false edges.

**What to label first.** Start with 60 development sequences, split across 15 actual edges, 15 misses, 15 pad/ground sounds and 15 doubtful, dropped or low catches. Include left-handers, different phones and noisy venues. Mark all plausible contact intervals, bat-holding hand, any turf contact and when keeper control becomes visible. These counts test feasibility. Expand before training until the held-out learning curve stabilizes.

**Why this is the recommendation.** The [ICC technology protocol](https://images.icc-cricket.com/image/upload/prd/bsxcho7ufe2pjban0wjp.pdf#page=96) distinguishes ordinary replay, sound-based detection and heat-based detection. A phone waveform has no such validation. Do not invest in thermal hardware for the first version. First measure how many cases audio resolves without introducing false edges. For a clip with strong edge evidence and an unseen catch, the expected output is `edge = supported, caught = NO_CALL, reason = keeper obscured`.

## 3. Stumping — was the striker out of ground when the keeper broke the wicket?

**Current code.** [wicket.py](../drs_core/wicket.py) looks for stump tilt near predicted ball arrival. [creases.py](../drs_core/creases.py) and [stance.py](../drs_core/stance.py) provide useful reference geometry. The current search can miss a later keeper action. None of these components establishes that a bail was removed or whether the batter was grounded at that instant.

**Best solution now.** Build a common wicket-break and grounding detector for both stumping and run-out. Use the main camera for clear cases only. For close calls, the first side camera should be aligned along the striker’s popping crease, framing the bails, keeper, bat and both feet.

**Time.** **26 days standalone** (16–41), including **21 days shared with run-out**. If the common engine already exists, stumping adds **5 days** (3–8). A reliable automated close-call function depends on the view.

| Task | Days | What to build |
|---|---:|---|
| K1 · Locate the operative line | 6 | Identify batting end, line edge and error band. Check against independently marked points. |
| K2 · Find the actual break | 5 | Search the wicket crop over time and bracket bail loss or stump removal. |
| K3 · Estimate ground contact | 5 | Track feet and held bat separately. Preserve prior ground state. |
| K4 · Compare the events | 5 | Use uncertainty intervals on one clock. Export synchronized enlarged views of line and bails. |
| T1 · Apply keeper rules | 5 | Connect striker, keeper, attempt, delivery and break facts. Include exception tests. |

### Research and implementation choices

[MCC Laws 7, 29 and 30](https://www.lords.org/getmedia/a4ef9f77-2a25-4f5b-a286-4601f08e6334/Laws-of-Cricket-2017-Code-4th-Edition-%282026%29_5.pdf) define the relevant crease edge, breaking the wicket and making ground. [ICC T20I Appendix D, section 4](https://images.icc-cricket.com/image/upload/prd/bsxcho7ufe2pjban0wjp.pdf#page=97) supplies a useful replay protocol for ordinary and approved LED wickets. Do not treat arbitrary flashes as approved LED evidence.

| Method | Cost and benefit | Limitation and choice |
|---|---|---|
| Manual frame bookmarks with a marked crease | 3–5 PD as a limited alternative. Gives fast access to disputed frames and labels. | Useful fallback. It cannot deliver unattended close decisions. |
| Registered wicket crops, temporal change and ground-contact tracks | K1–K4, 21 base PD. Stabilize the view, compare bails to their intact state and evaluate contact over time. | **Choose for the core.** Supports clear cases with a visible crease and wicket. Require separate visibility for each event. |
| Prompt-assisted masks followed by a small custom segmenter | Additional 12–25 PD plus masks. [SAM 2](https://arxiv.org/abs/2408.00714) can propagate prompted video masks for annotation. | Only if the needed pixels are present. Manually verify thin bails and bat tips. A silhouette alone does not determine height above ground. |
| Side-on high-rate footage or instrumented wicket | First paired stage 24 PD shared. Optional sensor adapter 5–10 PD plus equipment. | Best next investment for close cases. A sensor still requires correct timing, a verified break and ground evidence. |

### How to implement the shared engine

- Register the **back edge** of each popping crease. Store the end and direction explicitly. Estimate the projected uncertainty band from line thickness, calibration, occlusion and repeat annotations. The top of a raised bat projected behind the line is insufficient.
- Search across the relevant event window, independently of `wicket_motion`. Track intact, disturbed, completely removed, stump uprooted, already broken and indeterminate states. Require subsequent evidence that a lifted bail left the wicket. Handle a lodged bail, one bail already removed and remade wicket separately. Route play without bails to the configured procedure.
- Identify how the wicket was broken. A thrown ball can break it directly. For a hand or arm break, check the ball was held in the relevant hand with control. A mere touch is insufficient. A rebound from a fielder is a distinct case. [MCC clarification on run-outs](https://lawsofcricket.lords.org/announcements/MCC-issues-Run-out-clarification).
- Track the batter’s person and held bat. Estimate whether any valid part was grounded behind the line. Distinguish an airborne dive, an initial touch behind, a subsequent bounce in continued forward movement and leaving ground voluntarily. Retain the pre-break sequence required for Law 30.1.2.
- Estimate a time interval between last intact and first established break, and intervals for entering or leaving ground. Include exposure time, dropped frames, annotation uncertainty and any inter-camera residual. For a runner arriving, a break ending before the earliest grounding supports short of ground only if the prior state was out. Grounding before the break requires checking continued protection. For stumping, prove the striker out of ground throughout the break interval. Overlap or a hidden foot that could change the result means NO_CALL.

**Worked timing test.** A break at 1,200–1,217 ms and first grounding at 1,233–1,250 ms leave a 16 ms separation. With an additional ±10 ms on each event the ranges overlap. The system must withhold the timing verdict. Never pick the visually closest interpolated frame.

### How to implement stumping on top of the engine

Under [MCC Laws 27 and 39](https://www.lords.org/getmedia/a4ef9f77-2a25-4f5b-a286-4601f08e6334/Laws-of-Cricket-2017-Code-4th-Edition-%282026%29_5.pdf), evaluate the striker, keeper position, no-ball status, whether a run was attempted, ground at the fair break, keeper involvement and injury avoidance. A wide can still be stumped. A keeper rebound can qualify. Another fielder’s intervention changes the route.

- **Preferred T1, 5 PD incremental.** Use a rule sequence over keeper reception, ground-loss intervals, break and re-entry. Derive a conservative attempt candidate from direction and sustained movement. A forward lunge to play the ball alone does not prove an attempted run. Require clear evidence or abstain on intent.
- **Alternative** — collect the event frames for review in 2–3 PD if the far crease is hidden. A learned keeper-action classifier could add 12–20 PD after labelled sequences exist. It may help with event selection but cannot replace the ground and legality checks.
- **Camera decision.** The main view may resolve a clearly advanced batter with visible bails. A hidden back foot or glove blocks close decisions. Prioritize striker-end side capture for stumpings.
- **Acceptance.** Test back toe grounded, toe lifted and replaced, bat behind but airborne, no run attempted, run attempted, wide, no-ball, keeper infringement, rebound, third fielder, injury avoidance, bail wobble and already broken wicket. Report wrong dismissals separately from timing and intent abstentions.


**Sensor and model choice.** [Research on monocular human contact](https://arxiv.org/abs/2007.11678) illustrates why plausible pose estimates can violate ground constraints. In CricDRS, use ankle keypoints to locate the shoe, then track its lower boundary, motion and contact evidence. If the batter stands beyond the line but a back toe is hidden, an ankle estimate cannot rule out grounding. For LED footage, find the onset and verify permanent removal under the chosen rules. A bright pixel or shifted stump is only a search cue.

**First capture experiment.** Record 40 controlled keeper actions with 10 grounded returns, 10 clearly short returns, 10 lifted-foot or airborne-bat examples and 10 false triggers such as glove occlusion and bail wobble. Annotate last intact, first removed, lift and re-ground frames. If experts cannot resolve the ordering from the main view, prioritize the side camera over additional training. A clear wide with lawful keeper-only removal and no attempted run may produce both WIDE and STUMPED.

## 4. Run-out — which batter was short at which end?

**Current code.** No dedicated runner identity, end ownership, direct-hit detection or run-out rule engine was found. The stumping work supplies the two most expensive components, the wicket-break interval and the grounded-bat or body position.

**Best solution now.** Implement the nearest clearly visible end first. Run the common engine independently of the LBW trajectory. Add identification of the runner and how the wicket was broken. Keep separate capability flags for each end. A camera covering the striker’s end alone cannot validate a tight finish at the bowler’s end.

**Time.** **27 days standalone** (17–42), or **6 additional days** (4–9) after the shared engine. **Stumping and run-out together take 32 base days.** The six-day increment covers clear, unambiguous runners. Multi-player identity recovery and fine bat-tip segmentation are separate enhancements.

| Task | Days | Output |
|---|---:|---|
| K1–K4 · Wicket and crease measurements | 21 | Shared once with §3. |
| R1a · Choose the end and runner | 2 | Track approaches, crossing and competing grounds. Fail safely on an identity switch. |
| R1b · Determine how the wicket broke | 2 | Direct throw, rebound, controlled hand break, other or unknown. |
| R1c · Apply the rules and test | 2 | Fair break, correct batter, prior ground protection and legal exceptions. |

### Research and implementation choices

Under [MCC Laws 30 and 38](https://www.lords.org/getmedia/a4ef9f77-2a25-4f5b-a286-4601f08e6334/Laws-of-Cricket-2017-Code-4th-Edition-%282026%29_5.pdf), identify whose ground belongs to the broken end, confirm the ball was live and establish fielder involvement. Apply the run/dive protection and injury exceptions. A no-ball generally permits a run-out, with a critical keeper-only exception for a striker out of ground without attempting a run. Keep runner-specific special cases separate.

- **Preferred R1, 6 PD incremental.** Start with the visible end, one unambiguous runner and a clear throw or controlled removal. Maintain end ownership from the previous frames. Identify the throw, deflection or hand break. Resolve stumping first when relevant. Support either end once calibrated.
- **Alternative** — synchronized side tracking for a particular end improves timing and parallax. If identity swaps dominate, add 15–30 PD for player tracking across crossings and long occlusions. Require an independent identity check before naming a dismissed batter. Otherwise return the visible event only.
- **Acceptance.** Include direct hit, deflected throw, dropped ball during hand break, short bat, dive followed by bounce, both runners at one end, near/far end swap, broken wicket remade, no-ball plus genuine run, keeper-only exception and injury avoidance. Do not infer attempted run as a universal requirement. Treat an early non-striker dismissal under Law 38.3 as a separate future workflow.


| Solution | Key evidence | Best use for CricDRS |
|---|---|---|
| Local crop plus one runner | A side-calibrated crease, actual wicket state and the held bat or person can answer an unambiguous finish. | Default 27-day implementation. Restrict automation to visible cases with a known batter. |
| Multiple-object tracker plus bat segmentation | [ByteTrack](https://arxiv.org/abs/2110.06864) associates lower-confidence detections to reduce fragmented person tracks. It does not establish legal ground ownership or bat contact. | Use the 15–30 day extension if identities are lost. Associate each held bat to a hand and reject a switch near the break. |
| Dedicated crease cameras | [ICC camera layout](https://images.icc-cricket.com/image/upload/prd/bsxcho7ufe2pjban0wjp.pdf#page=86) illustrates end-specific run-out coverage. Side-on visibility reduces ambiguity from foreshortening. | Start with one covered end, then compare the opposite end. Budget shared side-camera work in §7.3. |
| LED or instrumented wicket | Supplies a timing cue for a verified removal. It does not show whether the bat was down. | Add only if ordinary bails dominate timing failures. The same 5–10 day adapter can serve stumping. |

### Implementation sequence

1. Trigger on a moving runner, incoming throw or wicket change. Preserve the earlier sequence through any crossing. A delivery trimmed at the keeper take may lack the throw entirely.
2. Identify both ends from calibrated stumps. Bind the relevant batter to the correct ground using movement history. Detect ball contact with a fielder and distinguish a direct hit from a hand breaking the wicket. A deflected throw need not be caught.
3. Find the first supported legal grounding behind the operative edge. Verify the bat is held at the relevant time. A detached sliding bat alone cannot make ground. Preserve the protection for a previously grounded runner continuing through the crease.
4. Compare time intervals as in §3. If both events are visible in the same view, prefer that clock. At an illustrative running speed of 7 m/s a runner travels **23 cm per frame at 30 fps** and **5.8 cm at 120 fps**. Four times the sampling rate can help only if the higher-rate frames are real and sharp.
5. Apply live-ball, ownership, fielder and exception rules. Report which end, which batter, the two original frame intervals and the reason. If timing is clear but identity is unknown, provide the timing fact and withhold the named dismissal.

**First capture experiment.** Use 48 sequences across both ends, divided between grounded arrivals, clearly short, airborne bat, dive-and-bounce, direct hit and hand-break or dropped-ball cases. Include runners crossing in similar clothing. Score identity errors, timing order, false dismissals and end-specific coverage separately. A main-camera system that cannot see the near crease should classify that end as unsupported.

## 5. Wide ball — where did the ball pass relative to the batter?

**Current code.** The ball tracker, calibrated field coordinates and batting stance are reusable. There is no complete passing-delivery path or Wide decision. The current contact workflow can end before the key observation for a leave.

**Best solution now.** Extend the current tracker through passage, estimate lateral distance and height in pitch coordinates and apply competition-specific movement and reach rules. This is a strong first new feature for an end-on camera. It depends less on seeing a grounded bat or the precise moment a bail falls. Start with clear off-side and leg-side misses. A universal painted line is insufficient.

**Time.** **10 days** (6–16) if tracking, stance and the shared fact interface are available. Allow another **6 days** of shared height work from §6 when accurate high-ball evaluation is required. Edge and no-ball evidence can be consumed as those components become available. Until then, withhold any Wide that depends on an unresolved override.

| Task | Days | Deliverable |
|---|---:|---|
| W1a · Extend the search window | 2 | Detect leaves, missed strokes and clear passage beyond the striker. |
| W1b · Locate the passage | 2 | Estimate lateral and vertical position with uncertainty in pitch coordinates. |
| W1c · Track stance and movement | 2 | Save stance at the required instants and recognize incomplete histories. |
| W2a · Apply the selected profile | 2 | Handle reach, movement, high bounce, contact and overrides. |
| W2b · Compare across fixtures | 2 | Test hand mirrors, changes of profile and reason text. |

### Research and implementation choices

**Why the profile matters.** [MCC Law 22](https://www.lords.org/getmedia/a4ef9f77-2a25-4f5b-a286-4601f08e6334/Laws-of-Cricket-2017-Code-4th-Edition-%282026%29_5.pdf#page=38) considers the striker’s positions since the ball came into play and normal batting position. [ICC Men’s T20I clause 22](https://images.icc-cricket.com/image/upload/prd/bsxcho7ufe2pjban0wjp.pdf#page=38) uses position at delivery in its comparison. Movement, normal stroke reach, contact as the ball passes and no-ball precedence still matter. Use the relevant head-height and short-ball provisions. Never hard-code a universal leg-side line.

| Solution | Estimate | Decision |
|---|---:|---|
| Fixed projected guide | 2–4 PD | Useful overlay for a local painted-line competition. Insufficient for a reach-based law unless that exact rule applies. |
| Passage geometry plus stance history and rules | W1/W2, 10 base PD | **Choose.** Reuse calibration, stance and tracking. Begin with extreme, uncontested cases. |
| Learned reach or end-to-end umpire imitation | +12–24 PD plus expert decisions | Consider only for residual reach uncertainty. Labels may encode a particular umpire or league. Require held-out umpire and ground tests. |

### Implementation sequence

1. Extend the detector beyond the arrival window for a leave or missed stroke. Estimate where the ball passed the striker and the required crease reference. Do not use only the bounce point or projected stump X.
2. Track the batter’s feet and stance from the relevant start through delivery and passage. Save normal position, hand, movement and approximate playable envelope. Use a validated range of plausible normal reach. If movement history is missing and material, withhold.
3. Exclude a confirmed no-ball and check contact with bat or person at passage. Distinguish a later rebound from the keeper. Evaluate bounced head-height separately. If the ball is outside all plausible reaches under the selected rule and no override remains, support an automatic wide. Borderline normal-stroke judgments remain unresolved.
4. **Test** right and left hand, step across, backing away, switch stance, missed sweep, pad brush, later rebound, extreme off side, high bounce, clipped start, free hit and a wide followed by a stumping. Score false wides, missed wides, passage error and abstention by profile.


**A concrete difference between competitions.** [IPL 2026 clause 22.1.4](https://documents.iplt20.com/bcci/documents/1775736835406_TATA_IPL_2026_Match_Playing_Conditions.pdf#page=48) specifically addresses a ball outside the return crease irrespective of position. That is a useful geometric test for that profile. Never import it into a different competition by assumption. Save example clips where the striker shuffles after release and replay the same measurements under each profile. An official should label the expected interpretation for the actual league.

**How to validate normal reach.** Collect 60 cases divided among conventional stance, movement across, backing away, leaves near each side and above-head bounces. Have two umpires independently mark clearly reachable, clearly beyond reach and indeterminate. Fit the automatic region only to clear cases in development. Measure disagreement and false wides separately for each movement type on a new set. If the input starts late, the MCC history may be unavailable even when the final passage is clear.

**Side camera benefit.** A striker-side view can verify height, passage time, stance depth or a possible touch. The main view remains the preferred lateral measurement. Do not replace it by trying to measure off-side width from a side-on line of sight.

## 6. No-ball — implement separate checks for each type of infringement

**Current code.** `--delivery no-ball` lets an externally reviewed fact exclude LBW. It does not detect an infringement. [metrology.py](../drs_core/metrology.py), [creases.py](../drs_core/creases.py), [physics_drs.py](../drs_core/physics_drs.py) and existing pose inference are starting points. A bowler-foot model, landing estimator and dedicated full-toss path are missing.

**Best solution now.** Start with the delivery types visible from the main camera. Inspect foot visibility before allocating training time. Where the bowler or umpire hides the popping crease, prioritize bounce and height checks and move close oversteps to the future bowling-end camera. A clear fault can support an automatic no-ball. Failure to see a fault does not certify a fair delivery.

**Time.** **21 days** (12–33) for the selected pilot checks. Front/back foot and delivery side take **11 days**. Height and bounce checks take **10 days**. This estimate excludes automatic detection of every possible no-ball offence.

| Task | Days | Output |
|---|---:|---|
| N1a · Test visibility and fit lines | 2 | Establish which ends and foot boundaries are observable. |
| N1b · Find landing and segment shoes | 5 | First contact interval, raised heel extent and uncertainty for each foot. |
| N2 · Evaluate foot rules | 4 | Front, back and side decisions with geometry fixtures and overlays. |
| H1 · Model unbounced height | 6 | Compare path hypotheses and projected height at the upright reference. |
| H2 · Evaluate other path faults | 4 | Rolling, multiple bounces, off-pitch and high-bounce routing with exceptions. |

### 6.1 Front foot, back foot and delivery side

[MCC Laws 7 and 21.5](https://www.lords.org/getmedia/a4ef9f77-2a25-4f5b-a286-4601f08e6334/Laws-of-Cricket-2017-Code-4th-Edition-%282026%29_5.pdf) require the correct back-foot landing inside and clear of the relevant return crease. At front-foot landing some part, including a raised part, must be behind the popping crease and satisfy the required side of the middle-stumps line. Assess the first landing, not where the sliding shoe finishes.

| Solution | Estimate | Decision |
|---|---:|---|
| Static crop classifier | 5–9 PD plus labels | Baseline only. A [grassroots no-ball preprint](https://arxiv.org/abs/2612.13816) found background cues nearly as informative as pose on a small still-image set. Its video trial is encouraging but limited. |
| Motion-based plant and shoe geometry | N1/N2, 11 base PD | **Choose when visible.** Pose proposes the event. Refine with shoe outlines and physical lines. [Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) is a heel/toe alternative to benchmark, not a precise shoe boundary. |
| Bowling-end side camera plus main view | Shared side-camera work in §7.3 | Preferred for tight front-foot cases. Main view can provide side/return-line context if visible. Recheck perspective on raised heel. |

**Tasks.** Establish bowling end and declared mode. Follow the bowler through the delivery stride. Bracket back and front landing using foot velocity, stance and visible shoe–ground contact. Fit the popping crease’s back edge, return crease’s inside edge and middle-stump axis. Estimate an interval for each margin across plausible landing frames. A ground homography applies only to grounded points. Use a vertical plane or conservative projection bound for a raised heel. A cropped heel cannot establish overstep.

**Decision and tests.** Report front, back and side separately. An unambiguous breach can establish a no-ball subject to the relevant revocations. Passing every foot test cannot certify the entire delivery. Test raised heel behind, toe on paint, slide after landing, back foot touching line, switched bowling side, worn paint, umpire occlusion, camera shake and frames starting after release. For the first 30 representative deliveries, if fewer than 10 show enough evidence to assess a given foot, redirect further work on that foot to side capture. This is a proposed investment threshold, not a rule of cricket.

### 6.2 Height, bouncing and other infringements

**Reference.** [MCC Laws 21, 22, 41 and Appendix A.6.10](https://www.lords.org/getmedia/a4ef9f77-2a25-4f5b-a286-4601f08e6334/Laws-of-Cricket-2017-Code-4th-Edition-%282026%29_5.pdf) distinguish a high unbounced ball, a ball bouncing over head height and an unfair delivery. The waist is the conventional trouser-top height of the upright striker at the popping crease. Do not substitute a crouched hip, image row or generic average. [ICC T20I clauses 41.6–41.7](https://images.icc-cricket.com/image/upload/prd/bsxcho7ufe2pjban0wjp.pdf#page=61) illustrate format-specific limits and warning procedures.

- **Cheap overlay, 2–3 PD alternative.** An umpire marks upright reference points. Good for setting up a session, weak when the batter changes or camera moves.
- **Preferred H1/H2, 10 PD.** Split roughly 6 PD for full toss and upright reference, 4 PD for bounce count, rolling, off-pitch and routing. Compare unbounced and bounced hypotheses. For an unbounced ball, estimate the actual or would-have-passed height at the popping crease before any interference. Establish a batter-specific upright interval using a calibrated reference sequence. Require the entire supported range above threshold. Withhold if the ball, waist or landing history is unresolved.
- **Side-based alternative.** Use a calibrated side view to measure crease-plane crossing and standing reference directly where visible. Budget +5–9 PD after the first side-camera stage for a dedicated height-estimator experiment. Test changed camera height and batter position.
- **Bounce rules.** Check for multiple bounces or rolling before the popping crease and any qualifying off-pitch landing before the striker’s wicket, subject to prior bat/body contact and the selected pitch definition. A detector dropout is not proof of no bounce. Distinguish a high bounced wide from a high full-toss no-ball. Count short balls by over only when match state exists.
- **Other no-balls.** Add explicit external facts for keeper position, field restrictions, bowler disturbing the wicket, dangerous bowling, undeclared mode, throwing and applicable dead-ball revocations. Several require a wider field, previous deliveries or umpire judgment. Flag them out of scope for automatic detection in this pilot.
- **Test** below/equal/above waist, advancing and crouched striker, intercepted full toss, unseen first bounce, shoulder versus head, second landing at either side of the crease, edge of pitch, earlier contact and over-limit context. Log height error against measured targets separately from the legal outcome.

### 6.3 Data and automation boundaries

- **Foot set.** Reuse the first 30 visibility checks, then stage at least 20 legal plants, 20 clear faults and 20 close or obscured plants. Mark the contacted foot, first contact interval, full shoe outline, painted line, claimed delivery side and error band. Split by venue and bowler. A learned classifier that relies on a ground’s background will fail this split.
- **Height set.** Record 15 below, 15 close and 15 above the upright reference using a measured target without a batter in the ball path. Add real clips of advancing, crouching and left-handed batters. A pose landmark alone is an approximate proxy. Compare estimated height against known target height before using batter-specific decisions.
- **Bounce set.** Stage 10 examples each of single bounce, double bounce, rolling and off-pitch delivery. Include partial occlusion and prior contact. Measure event count and first-landing position. Exclude unsupported path types from automatic decisions until validated.
- **When to spend more.** If a clear shoe is visible but segmentation fails, test a shoe-specific mask model for another 8–15 days. If the shoe is hidden, use the side angle first. If the height error band straddles the waist, use a calibrated striker-side view or withhold. When any no-ball is confirmed, suppress Wide and ineligible dismissals while still evaluating a possible run-out.

## 7. Recommended implementation order, shared work and release requirements

### 7.1 Time by feature

Time is in engineering person-days (PD). The first column assumes the present repository and common services described below. The second charges shared work to the first feature using it. If the order changes, transfer the shared days to the feature built first.

| Feature | Standalone base PD | PD counted in combined plan | Main-camera priority |
|---|---:|---:|---|
| LBW remaining | 38 | 38 | Fix the largest measured error first. Complete contact automation alongside catches. |
| Caught behind | 36 | 21 | Begin two-window replay now. Develop audio and contact using the same labelled events. |
| Stumping | 26 | 26 | Start with visibility and wicket-break timing. |
| Run-out | 27 | 6 | Add end and runner logic once stumping measurements work. |
| Wide | 10 | 10 | First new automated passage check from the main view. |
| No-ball | 21 | 21 | Start with visible path faults and a short trial of bowling-foot visibility. |
| **Unique feature engineering** | | **122** | **75–199 PD across the low and high scenarios.** |

A development day covers implementation and component testing by an engineer familiar with this stack. These are planning estimates based on remaining code and data needs. Research papers do not establish development time. Low assumes clear existing footage. Base allows one test-and-fix cycle and one targeted contact experiment. High allows harder integration and a second attempt. Optional alternatives in individual sections are outside the chosen estimate.

**Shared engineering beyond individual features — 78 base days.** This covers the difference between modules and a field pilot.

| Shared work | Low / base / high PD | Tasks and exit |
|---|---:|---|
| Inputs and rules | 10 / 16 / 23 | 3 days to freeze code, weights and footage, 5 to build repeatable scoring, 3 to agree rule fixtures, 5 for source clocks and per-clip records. |
| Integration | 10 / 14 / 22 | 6 days for the common viewer, 4 for unattended requests and 4 to resolve cross-feature conflicts and export results. |
| Qualification | 15 / 24 / 38 | 12 days to measure confidence and lock thresholds. 12 for unattended shadow calls, independent flags and comparisons to expert inputs. |
| Release | 15 / 24 / 38 | 6 days for frozen field tests, 6 to fix and verify regressions, 5 for packaging and rollback, 7 for two shadow sessions and a release decision. |
| **Combined main-camera pilot** | **125 / 200 / 320** | **122 feature days plus 78 shared days at base.** Excludes calendar waits for footage, staff and procurement. |

### 7.2 Suggested timeline

No team, weekly hours or deadline have been committed. This example uses two people, one on vision and one on application/rules, each contributing four focused days per week. The one-person column uses four days per week. Months of waiting for unseen evidence cannot be predicted from engineering effort. The examples assume timely access to labelled clips and a reviewer.

| Phase and exit | PD | Two people | One person |
|---|---:|---|---|
| 1. Inventory, timing, rule fixtures and baseline. Start collection for all six features immediately. | 16 | Weeks 1–2 | Weeks 1–4 |
| 2. LBW baseline and top fix, common viewer, linked zoom and caught-behind windows. Stop the first LBW pass here. | 24 | Weeks 3–5 | Weeks 5–10 |
| 3. Wide passage, full-toss and bounce checks plus unattended feature output. | 24 | Weeks 6–8 | Weeks 11–16 |
| 4. Foot checks, waveform and shared contact baseline. Start 4 days of wicket timing logic. | 24 | Weeks 9–11 | Weeks 17–22 |
| 5. Complete crease and wicket work. Add stumping and run-out. Resolve cross-feature rules. | 32 | Weeks 12–15 | Weeks 23–30 |
| 6. Train and compare contact, add acoustic evidence, automate eligible LBW and catch branches. | 32 | Weeks 16–19 | Weeks 31–38 |
| 7. Calibrate on validation data. Run predictions without using them to alter live rulings. Freeze thresholds and code. | 24 | Weeks 20–22 | Weeks 39–44 |
| 8. Independent field evaluation, packaging, rollback and launch decisions by feature. | 24 | Weeks 23–25 | Weeks 45–50 |

**Earliest useful demo** — the end of phase 2 shows zoom, LBW and caught-behind evidence. Phase 3 adds unattended Wide and path checks using known context or explicit unknowns. Phase 6 integrates all six feature paths. Phase 8 enables only those demonstrably fit for the intended conditions. When one view cannot supply a critical fact, publish that limitation and defer its training budget.

**Capacity calculation.** Divide remaining PD by the team’s combined focused days per week, then add any collection wait that cannot overlap. At 8 PD/week, 200 PD takes 25 weeks. A 20% planning reserve makes it 30 weeks. At 4 PD/week the same figures are 50 and 60 weeks. With no staffing there is no start or finish date. Balance tasks across the two roles using rule fixtures while vision work proceeds. Reforecast after the first 10 working days.

### 7.3 How to add the future side camera

See the [synchronized camera pilot](SYNCED_CAMERA_PLAN.md) for the current code integration points, saved-batch findings and a 30-delivery field test.

**Which end to buy for first?** If disputed stumpings, striker-end run-outs and LBW timing dominate, put the camera along the striker’s popping crease. If oversteps dominate, put it along the bowler’s popping crease. For practice, move the same camera between drills and recalibrate. A single tightly framed camera cannot cover both ends at the same time. With ends changing between overs, label the physical end separately from batting and bowling roles.

| Feature | Main camera contributes | Best additional view and constraint |
|---|---|---|
| LBW | Lateral line, stump alignment, projected path | Wider striker-side view covering bounce area through pads for depth and timing. A tight crease crop cannot see an earlier bounce. |
| Caught behind | Incoming track, bat window, possible audio | Unobstructed striker/keeper view for glove, carry and control. A tight foot camera may exclude the catch. |
| Stumping | Overall play and attempted run | Striker crease side-on, both feet, bat toe, keeper, ground and bails. |
| Run-out | Runner identity, throw and end | Side-on view of the actual broken end. Another end needs another setup. |
| Wide | Lateral reach and movement | Striker-side height or contact verification. Keep line measurements in the main view. |
| No-ball | Whole delivery, multiple bounces, delivery side | Bowling-end side for foot plant. Striker-side for waist height. These are different camera jobs. |

**Capture design.** Keep the main camera fixed behind the bowler, center the stumps, preserve both creases where possible and avoid zoom during a delivery. Record original files from before the run-up through completed catch, throw or return. For laboratory comparisons start with true 1080p60 or better if available. Trial 120 fps for crease events in good light, checking exposure, blur, resolution and whether audio is retained. At 25 m/s the ball travels about 83 cm between 30 fps frames, 42 cm at 60 and 21 cm at 120. Better sampling reduces time gaps but does not recover hidden objects.

**Technical options and time**

1. **Pair recordings and link playback, 9 days (5–14).** Write delivery ID, physical end, source digest, camera ID, lens settings and original frame timestamps. Start with two ordinary phones. Record a shared visible timing signal at the beginning and end and at least one intermediate verification event. Use [ffprobe frame and stream metadata](https://www.ffmpeg.org/ffprobe.html) to preserve original timing. Encoded timestamps are not necessarily physical capture time for slow-motion files. Fit a scale and offset between clocks, validate on held-out events and split on dropped frames or cuts. Audio correlation is a secondary cue after correcting for microphone location.
2. **Use each angle independently, 15 days (9–25).** Calibrate each camera against measured crease points and vertical wicket landmarks. Reuse [OpenCV pose and calibration functions](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html). Test ground and bail heights separately. Prefer one camera for both break and grounding when possible. Use the side for foot landing or contact time and the main for lateral flight. Preserve the single-camera path on missing input. These first two steps cost **24 base days** and provide the preferred first upgrade.
3. **Fuse only after evidence, another 24 days (14–40).** Match ball candidates by time and geometric consistency. Jointly fit the continuous trajectory to both views with per-view error weights. Reject wrong ball associations, weak viewing angles and implausible residuals. At 25 m/s a 4 ms clock error corresponds to 10 cm along the path. If the relevant tolerance is 5 cm, timing alone must contribute less than 2 ms. A manually aligned pair at 30 fps seldom establishes that. Keep linked replay if timing cannot be validated.
4. **If timing limits progress**, investigate controlled capture. [Google Research](https://research.google/pubs/wireless-software-synchronization-of-multiple-distributed-cameras/) demonstrates software coordination before capture. [Rolling-shutter synchronization research](https://arxiv.org/abs/1902.11084) uses abrupt lighting changes to infer timing. Neither result promises sub-frame accuracy on unrelated exported clips. A custom synchronized recording app or triggered hardware is a separate procurement and development decision.

**Experiment before spending on fusion.** Record 30 paired drills for feasibility across three setups. Include clear bounces and pass-through deliveries, occluded pad contacts and near-crease events. Compare main-only, side-assisted timing and the joint fit on the same deliveries against independent marks or an additional reference recording. Measure timing residuals, bounce error, wicket-plane error, wrong calls and additional resolved reviews. Require a measurable improvement on fresh data with no unacceptable increase in wrong calls. Thirty drills do not qualify a release. The full camera extension is **48 PD (28–79)**, about six weeks at 8 PD/week, separate from the main plan.

### 7.4 Training and release requirements

**What the audit established.** The project has the ball and pose weights plus two calibration models, 20 test modules and a Python CLI. All 146 unit tests passed. The workspace contains 20 MP4s in the main sample folder and six archived. Of those 26, 22 are around 25–30 fps, four are 60 fps and 19 contain an audio stream. The roughly 100 clips discussed in Questions.txt were not all identifiable here. Reconcile originals, overlapping trims, permissions and same-delivery angles before assigning a split.

**Historical evidence.** The 51 saved reports cover 21 video basenames, with four tracked, 11 recovered, 11 estimated, 23 unavailable and two errors. Of the unavailable results, 15 stopped on incoming flight and eight on calibration. Of 25 records with an LBW status, all withheld a decision. Older versions, repeated clips and settings differ. These counts indicate where to investigate. They cannot establish field accuracy. The [older roadmap](IMPROVEMENT_ROADMAP.md) and [BlurBall proposal](BLURBALL_INTEGRATION.md) are experimental proposals. TrackNet and BlurBall are not established replacements for the active detector.

**Performance constraint.** One check of match-v4 without rendering took about 369 seconds on the available CPU-only PyTorch environment. That result does not predict GPU speed. Keep the initial plan file-based. Benchmark cold and warm p50/p95 times per stage on the intended hardware before scheduling live operation.

**Data work to start in parallel**

1. Assign a capture owner and two independent cricket reviewers. Use the feature-specific starter sets as collection targets, not counts of available data. Add 60 LBW development deliveries spread across hands, contact order, camera quality, clear misses and uncontested continuations. Reuse clips for multiple labels but count a delivery once in any evaluation.
2. Store session, venue, delivery, camera, batter hand, ball type, pitch length, timestamps, line points, event intervals, visibility, reasons, reference decision and disagreement. Never force a hidden event into a positive or negative training label. Retain an unknown class. Agree permitted uses, access, retention and deletion for original footage.
3. Pilot 10 clips to measure annotation time. As an illustrative labour budget, 300 deliveries at 6 minutes each with two reviewers take 60 reviewer-hours. Another 1,500 detailed frames at 45 seconds each take 18.75 hours, before adjudication and capture. These are additional to the engineering days. Replace assumed rates after the pilot.
4. Group all trims, repeated takes of the same delivery and camera angles together. Reserve whole venues or sessions for final testing. Start around 60% training, 20% validation and 20% test only when groups and examples allow it. Never randomly split adjacent frames. Build a separate rare-case challenge set and report natural match coverage separately.
5. Train only for demonstrated gaps. Reuse existing ball weights until visible-ball misses justify a challenger. Prioritize blade, holding glove, pad and contact labels shared by LBW and catches. Then consider shoe or bail segmentation where pixels are sufficient. Keep rules separate from learned detectors. Save model, label, threshold, code and profile versions. Compare each candidate against the same baseline and roll back regressions.

**Release criteria**

- **Rule correctness.** All deterministic fixtures pass. Include no-ball versus Wide, no-ball plus keeper-only removal without a run, no-ball plus ordinary run-out, Wide plus stumping, bat-first LBW, and caught taking precedence where applicable. Apply free-hit restrictions and dead-ball timing only for the selected competition. Keep [MCC](https://www.lords.org/mcc/about-the-laws-of-cricket) and [ICC playing conditions](https://www.icc-cricket.com/about/cricket/rules-and-regulations/playing-conditions) versioned separately. The actual league has not been specified.
- **Automatic evidence.** Each branch records CALL with a value, NO CALL with missing evidence, NOT APPLICABLE or ERROR. Include original frames, source clock, model and rule version. Manual corrections remain separate. A passing foot check never authorizes every dismissal. Resolve unknown eligibility before a positive OUT. A technical error must never appear as NOT OUT.
- **Performance reporting.** For each feature report wrong automatic decisions divided by automatic decisions, coverage divided by all in-scope cases, false OUT, missed OUT, false extras, unresolved cases and technical failures. Break down by camera, venue, hand, lighting and speed. Evaluate labelable events and all submitted cases separately. [Selective classification research](https://arxiv.org/abs/2010.14134) explains why aggregate improvement can conceal weaker groups.
- **Proposed initial risk limit.** Discuss a maximum 1% wrong-call rate per enabled branch with the competition before release. With zero errors in 299 independent automatic answers, the one-sided 95% exact upper error bound is just below 1% using `1 − 0.05^(1/n)`. This is an illustrative qualification target, not observed accuracy or an ICC standard. With any errors, recompute the [exact binomial bound](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm). Correlated repeats do not count as independent. Check positive dismissals separately so easy negatives cannot hide false OUTs.
- **Data determines launch.** At 30% coverage, 299 answers require roughly 997 eligible examples on average. A rare event may take far longer to collect than to code. Freeze thresholds, evaluate untouched footage, run two shadow sessions and obtain sign-off for each outcome and supported view. Keep unqualified branches in evidence-only mode. A branch answering almost nothing is not a useful release even with zero errors.

**Decision for the next sprint.** Close the bounded LBW measurement cycle, start the shared bat-contact labels and extend tracking through a missed shot. In parallel, collect full keeper actions and test how often the main view actually shows feet and bails. Use those visibility counts to choose which end gets the first side camera.
