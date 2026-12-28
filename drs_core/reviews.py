"""Independent Wide and Bowled reviews for one behind-bowler delivery."""
from dataclasses import asdict, dataclass, replace

from .delivery_evidence import DeliveryEvidence, collect_evidence
from .metrology import WICKET_OUTER_HALF_W
from .wide import WideOptions, add_wide_args, validate_wide_args, wide
from .batter_reference import Batter, observe_batter, observe_guard, release_frame
from .wide_recovery import recover_crossing
from .wide_image import recover_image_track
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
    parser.add_argument("--review", dest="review_mode", default="auto" if saved else "lbw",
                        choices=("wide", "bowled", "auto") if saved else ("lbw", "wide", "bowled", "auto", "runout"),
                        help="Auto adds Wide and Bowled to LBW. Runout is a separate side-on review." if not saved
                        else "Select Wide, Bowled or both (auto).")
    if not saved:
        parser.add_argument("--break-frame", type=int, help="Reviewed wicket break, zero-based source frame")
        parser.add_argument("--wicket-box", type=int, nargs=4, metavar=("X","Y","W","H"),
                            help="Side-on wicket rectangle in source pixels at the break")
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
    if any(getattr(args, k, None) is not None for k in
           ("break_frame", "wicket_box", "crease_point", "runout_decision")):
        if args.review_mode != "runout":
            parser.error("Run-out options require --review runout")
        if args.break_frame is None or args.break_frame < 0:
            parser.error("Supply a non-negative --break-frame for reviewed run-out inputs")
    if not WICKET_OUTER_HALF_W < args.wide_guide_m < float("inf"):
        parser.error("Wide guide must be finite and outside the wicket")
    if args.wide_reach == "beyond" and args.wicket_event == "delivered-ball":
        parser.error("The ball cannot pass wide of the wicket and break it")
    if args.wide_reach != "unknown" and args.review_mode not in ("auto", "wide"):
        parser.error("--wide-reach requires --review wide or auto")
    if args.wicket_event != "unknown" and args.review_mode not in ("auto", "bowled"):
        parser.error("--wicket-event requires --review bowled or auto")
    if getattr(args, "calibration_only", False) and args.review_mode != "lbw":
        parser.error("Delivery reviews need ball tracking")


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
    if not wicket.intersects or wicket.motion_frame is None:
        return _result("withheld", None, "No corroborated stump movement at ball arrival")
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
                       frames=None, estimate=None, pose=None, cached=None):
    """Return additive bundle fields only for requested reviews."""
    if getattr(args, "review_mode", "lbw") == "lbw":
        return {}
    facts = ReviewFacts(args.delivery, args.first_contact, args.batter_hand,
                        args.wide_reach, args.wicket_event)
    ev = collect_evidence(track, cal, timing, failure)
    results = {}
    if args.review_mode in ("wide", "auto"):
        try:
            results["wide"] = _review_wide(args, facts, ev, track, estimate, cal, timing, frames, pose, cached)
        except (ValueError, RuntimeError, InferenceError, cv2.error) as exc:
            # A failed optional pose pass must not discard LBW or Bowled.
            results["wide"] = _result("unavailable", None, f"Wide review failed: {exc}")
    if args.review_mode in ("bowled", "auto"):
        results["bowled"] = bowled(ev, facts)
    for name, result in results.items():
        print(f"[{name.upper()}] {result['decision'] or result['status'].upper()} | "
              + " | ".join(result["reasons"]))
    return dict(delivery_evidence=asdict(ev), review_inputs=asdict(facts), reviews=results)


def _review_wide(args, facts, ev, track, estimate, cal, timing, frames, pose, cached):
    options = WideOptions(**{k: getattr(args,k) for k in WideOptions.__annotations__})
    wide_ev, source = ev, track
    if frames is not None and not track and estimate and estimate.get("points"):
        first = estimate["points"][0]["frame"]
        source = dict(f0=first)
        if estimate.get("curves_3d") and "v_at_bounce" in estimate:
            source.update(t0_abs=float(timing["t_true"][first]),
                          r0=estimate["curves_3d"]["pre_bounce"][0], v0=estimate["v_at_bounce"])
    guard = None
    if frames is not None and pose is not None and not facts.hand:
        stop, _ = release_frame(source or {}, timing, options.wide_release_frame)
        if stop is None and source:
            stop = source["f0"]
        guard = observe_guard(frames, cal, timing, pose, stop)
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
    saved = (Batter(**cached) if cached and pose is None
             and options.wide_release_frame is None else None)
    person = guard or saved or Batter()
    if wide_ev.passage and frames is not None:
        if not saved:
            person = observe_batter(source, wide_ev.passage, frames, cal, timing, pose,
                                    options.wide_release_frame,
                                    anchor=recovery["anchor"] if recovery else None)
        if guard:
            conflict = (guard.hand_estimate and person.hand_estimate and
                        guard.hand_estimate != person.hand_estimate)
            person = replace(person, hand_estimate=None if conflict else guard.hand_estimate,
                             hand_frames=guard.hand_frames)
    report = wide(wide_ev, facts, args.wide_guide_m, person, options,
                  provisional=recovery is not None)
    if recovery:
        report.update(image_track=recovery, passage=asdict(wide_ev.passage))
    if diagnostics:
        report["image_tracking"] = diagnostics
        if diagnostics.get("reason") and report["status"] == "unavailable":
            report["reasons"].append(diagnostics["reason"])
    if guard:
        report["guard"] = asdict(guard)
    report.setdefault("hand_source", "reviewed" if facts.hand else
                      "estimated" if person.hand_estimate else "unknown")
    return report
