"""Independent Wide and Bowled reviews for one behind-bowler delivery."""
from dataclasses import asdict, dataclass, replace

from .delivery_evidence import DeliveryEvidence, collect_evidence
from .metrology import WICKET_OUTER_HALF_W
from .wide import WideOptions, add_wide_args, validate_wide_args, wide
from .batter_reference import Batter, observe_batter, observe_guard, release_frame
from .wide_recovery import recover_crossing
from .wide_image import recover_image_track
from .wide_observations import detections, separation, wicket_passage
from .wide_toss import airborne_crossing
import cv2
from .inference import InferenceError


@dataclass(frozen=True)
class ReviewFacts:
    delivery: str = "unknown"
    first_contact: str = "unknown"
    hand: str | None = None
    wide_reach: str = "unknown"
    wicket_event: str = "unknown"


def add_delivery_args(parser, *, saved=False):
    add_wide_args(parser)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--review", dest="review_mode", default="auto" if saved else "lbw",
                       choices=("wide", "bowled", "auto") if saved else ("lbw", "wide", "bowled", "auto", "runout", "noball", "ball"),
                       help="Auto adds Wide and Bowled to LBW. Ball, runout and noball are separate reviews." if not saved
                       else "Select Wide, Bowled or both (auto).")
    if not saved:
        modes.add_argument("--ball-only", dest="review_mode", action="store_const", const="ball",
                           help="Track the ball in 2D with the selected ball model (same as --review ball)")
        parser.add_argument("--wicket-mode", choices=("auto", "bails", "led", "contact"), default="auto",
                            help="Select bail separation, LED onset or ball contact for wickets without bails")
        parser.add_argument("--break-frame", type=int, help="Reviewed wicket break, zero-based source frame")
        parser.add_argument("--wicket-box", type=int, nargs=4, metavar=("X","Y","W","H"),
                            help="Fixed wicket rectangle for automatic timing, or box at --break-frame")
        parser.add_argument("--crease-point", type=int, nargs=2, metavar=("X","Y"),
                            help="Centre of the crease close-up in source pixels at the break")
        parser.add_argument("--runout-decision", choices=("out", "not-out"),
                            help="Reviewer's final call, requires --break-frame")
    parser.add_argument("--wide-guide-m", type=float, default=.89,
                        help="Lateral screening guide from middle stump in metres, either side")
    parser.add_argument("--wide-reach", choices=("unknown", "beyond", "within"), default="unknown",
                        help="Reviewed passage past wicket and normal stroke reach including movement")
    parser.add_argument("--wicket-event", choices=("unknown", "delivered-ball", "intact", "other"),
                        default="unknown", help="Reviewed fair break by delivery, intact or other cause")


def validate_delivery_args(parser, args):
    validate_wide_args(parser, args)
    depth = getattr(args, "contact_depth_m", None)
    sigma = getattr(args, "contact_depth_sigma_m", None)
    if depth is not None or sigma is not None:
        if (depth is None or sigma is None or not 0 < depth < args.pitch_length
                or not 0 < sigma < float("inf") or args.contact_frame is None or args.contact_frame < 0
                or args.first_contact not in ("bat", "pad", "simultaneous")
                or args.review_mode not in ("auto", "lbw", "bowled", "wide")):
            parser.error("Measured depth requires a reviewed interception frame and type, distance within the pitch and positive sigma")
    if args.review_mode in ("noball", "ball") and (
            any(getattr(args, key, "unknown") != "unknown" for key in ("delivery", "first_contact", "shot"))
            or getattr(args, "contact_frame", None) is not None):
        parser.error(f"--review {args.review_mode} does not accept reviewed delivery facts")
    if getattr(args, "wicket_mode", "auto") != "auto" or any(
            getattr(args, k, None) is not None for k in
            ("break_frame", "wicket_box", "crease_point", "runout_decision")):
        if args.review_mode != "runout":
            parser.error("Run-out options require --review runout")
        if args.break_frame is not None and args.break_frame < 0:
            parser.error("Supply a non-negative --break-frame")
        if args.runout_decision and args.break_frame is None:
            parser.error("--runout-decision requires --break-frame")
    if not WICKET_OUTER_HALF_W < args.wide_guide_m < float("inf"):
        parser.error("Wide guide must be finite and outside the wicket")
    if args.wide_reach == "beyond" and args.wicket_event == "delivered-ball":
        parser.error("The ball cannot pass wide of the wicket and break it")
    if args.wide_reach != "unknown" and args.review_mode not in ("auto", "wide"):
        parser.error("--wide-reach requires --review wide or auto")
    if args.wicket_event != "unknown" and args.review_mode not in ("auto", "bowled", "wide"):
        parser.error("--wicket-event requires --review wide, bowled or auto")
    if getattr(args, "calibration_only", False) and args.review_mode != "lbw":
        parser.error("--calibration-only cannot be combined with a separate review")


def _result(status, decision, *reasons, **details):
    return dict(status=status, decision=decision, reasons=list(reasons), **details)


def bowled(ev, facts):
    if facts.delivery == "no-ball":
        return _result("excluded", "NOT BOWLED", "No-ball excludes Bowled")
    if facts.wicket_event in ("intact", "other"):
        return _result("excluded", "NOT BOWLED", "No qualifying break by the delivery")
    if ev.issues:
        return _result("unavailable", None, *ev.issues)
    wicket = ev.wicket
    if not wicket.intersects:
        return _result("withheld", None, "Projected path misses the wicket or reaches ground first")
    if wicket.motion_frame is None:
        return _result("withheld", None, "No corroborated stump movement at ball arrival")
    if (len(set(wicket.detector_frames)) < 2 or wicket.confirmation_frame is None
            or wicket.confirmation_frame <= wicket.motion_frame):
        return _result("withheld", None, "Need distinct approach detections and persistent stump movement")
    details = dict(frame=wicket.motion_frame)
    if facts.wide_reach == "beyond":
        return _result("withheld", None, "Reviewed passage conflicts with wicket movement", **details)
    reasons = []
    if facts.delivery != "legal":
        reasons.append("Confirm delivery legality")
    if facts.wicket_event != "delivered-ball":
        reasons.append("Confirm fair break by delivery without intervening player, umpire or other wicket")
    if (ev.deflection or ev.contact != "wicket_candidate") and facts.first_contact == "unknown":
        reasons.append("Resolve competing contact evidence")
    if reasons:
        return _result("candidate", None, *reasons, **details)
    return _result("reviewed", "BOWLED", "Reviewed delivery and corroborated wicket break", **details)


def additional_reviews(args, track=None, cal=None, timing=None, failure=None, *,
                       frames=None, estimate=None, pose=None, cached=None, candidates=None):
    """Return additive bundle fields only for requested reviews."""
    if getattr(args, "review_mode", "lbw") == "lbw":
        return {}
    facts = ReviewFacts(args.delivery, args.first_contact, args.batter_hand,
                        args.wide_reach, args.wicket_event)
    ev = collect_evidence(track, cal, timing, failure)
    results = {}
    if args.review_mode in ("wide", "auto"):
        try:
            results["wide"] = _review_wide(args, facts, ev, track, estimate, cal, timing,
                                           frames, pose, cached, candidates)
        except (ValueError, RuntimeError, InferenceError, cv2.error, ArithmeticError,
                KeyError, IndexError, TypeError, AttributeError) as exc:
            # A failed optional pose pass must not discard LBW or Bowled.
            results["wide"] = _result("unavailable", None, f"Wide review failed: {exc}")
    if args.review_mode in ("bowled", "auto"):
        results["bowled"] = bowled(ev, facts)
    for name, result in results.items():
        print(f"[{name.upper()}] {result['decision'] or result['status'].upper()} | "
              + " | ".join(result["reasons"]))
    return dict(delivery_evidence=asdict(ev), review_inputs=asdict(facts), reviews=results)


def _review_wide(args, facts, ev, track, estimate, cal, timing, frames, pose, cached, candidates):
    options = WideOptions(**{k: getattr(args,k) for k in WideOptions.__annotations__})
    wide_ev, source = ev, track
    if frames is not None and not track and estimate and estimate.get("points"):
        first = estimate["points"][0]["frame"]
        source = dict(f0=first)
        if estimate.get("curves_3d") and "v_at_bounce" in estimate:
            source.update(t0_abs=float(timing["t_true"][first]),
                          r0=estimate["curves_3d"]["pre_bounce"][0], v0=estimate["v_at_bounce"])
    flight = track or estimate or {}
    rows = detections(flight,candidates,cal,timing) if frames is not None else {}
    observed = wicket_passage(track,ev,rows,cal,timing)
    diagnostics = {}
    recovery = None
    if frames is not None and source and not ev.passage and (not track or not ev.issues):
        recovered = None if track else recover_crossing(estimate, frames, cal, timing)
        if not recovered:
            recovered = recover_image_track(track or estimate, frames, cal, timing, diagnostics)
        if recovered:
            passage, recovery = recovered
            if track:
                wide_ev = replace(ev, passage=passage, passage_issue=None)
            else:
                contact = estimate.get("contact", {})
                wide_ev = DeliveryEvidence(contact=contact.get("classification",contact.get("status","unresolved")),
                                           deflection=bool(contact.get("deflection")), passage=passage)
    full_toss = False
    if not track and not recovery and rows:
        airborne = airborne_crossing(rows,cal,timing)
        if airborne:
            passage,recovery,source = airborne
            full_toss = True
            contact = flight.get("contact", {})
            wide_ev = DeliveryEvidence(contact=contact.get("classification",contact.get("status","unresolved")),
                                       deflection=bool(contact.get("deflection")), passage=passage)
    if source and rows and pose is not None and options.wide_release_frame is None:
        bracket = separation(source,rows,frames,cal,timing,pose)
        if bracket:
            source = dict(source, separation=bracket)
    guard = None
    if frames is not None and pose is not None and not facts.hand:
        stop, _ = release_frame(source or {}, timing, options.wide_release_frame)
        if stop is None and source:
            stop = source["f0"]
        guard = observe_guard(frames, cal, timing, pose, stop)
    saved = (Batter(**cached) if cached and pose is None and not full_toss
             and options.wide_release_frame is None and options.wide_start_frame is None else None)
    person = guard or saved or Batter()
    if wide_ev.passage and frames is not None:
        if not saved:
            pixels = {p["frame"]:(p["u"],p["v"]) for p in flight.get("inliers",())
                      if p["frame"] in rows and (p.get("u"),p.get("v")) in rows[p["frame"]]}
            if recovery:
                pixels = {p["frame"]:p["pixel"] for p in recovery.get("observations",())}
            if observed:
                pixels.update(zip(observed["frames"],observed["pixels"]))
            at = wide_ev.passage.time_s
            pixels = {i:p for i,p in pixels.items() if -.09 <= timing["t_true"][i]-at <= .06}
            person = observe_batter(source, wide_ev.passage, frames, cal, timing, pose,
                                    options.wide_release_frame,
                                    anchor=recovery["anchor"] if recovery and not full_toss else None,
                                    history_start=options.wide_start_frame, contact_pixels=pixels,
                                    mcc=options.wide_profile=="mcc")
        if guard:
            conflict = (guard.hand_estimate and person.hand_estimate and
                        guard.hand_estimate != person.hand_estimate)
            person = replace(person, hand_estimate=None if conflict else guard.hand_estimate,
                             hand_frames=guard.hand_frames)
    if person.contact_cues:
        wide_ev = replace(wide_ev, contact="possible_striker_contact")
    report = wide(wide_ev, facts, args.wide_guide_m, person, options,
                  provisional=recovery is not None, observed_passage=bool(observed), full_toss=full_toss)
    report.update(wicket_passage=observed, contact_screen=wide_ev.contact)
    if recovery:
        report.update(image_track=recovery, passage=asdict(wide_ev.passage))
        # Keep the existing approximate zoom available if the guard correction alone
        # now prevents a Wide candidate. Airborne-only fits never steer shared zoom.
        if (not full_toss and report.get("side") == "off" and report.get("line") == "outside"
                and report["status"] == "withheld" and report.get("reach_line") != "outside"
                and wide_ev.contact == "unresolved" and not wide_ev.deflection):
            report["zoom_crossing"] = True
    if diagnostics:
        report["image_tracking"] = diagnostics
        if diagnostics.get("reason") and report["status"] == "unavailable":
            report["reasons"].append(diagnostics["reason"])
    if guard:
        report["guard"] = asdict(guard)
    report.setdefault("hand_source", "reviewed" if facts.hand else
                      "estimated" if person.hand_estimate else "unknown")
    return report
