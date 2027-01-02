"""Clause 22 review. Geometry screens candidates. Match facts are supplied separately."""
from dataclasses import asdict, dataclass, replace
from .batter_reference import Batter
from .metrology import BALL_RADIUS_M, STUMP_HEIGHT, WICKET_OUTER_HALF_W
from .wide_match import parse_match, apply_match

PROTECTED = .3048
LIMITS = {"t20i": 1, "odi": 2, "test": 2, "mcc": None}


@dataclass(frozen=True)
class WideOptions:
    wide_profile: str = "t20i"
    batter_height_m: float | None = None
    shoulder_height_m: float | None = None
    release_legs_m: tuple | None = None
    crossing_legs_m: tuple | None = None
    wide_release_frame: int | None = None
    short_balls_before: int | None = None
    short_ball_limit: int | None = None
    wide_passed: bool = False
    wide_body_contact: bool = False
    test_strict_leg: bool = False
    wide_match: str | None = None
    waist_height_m: float | None = None
    wide_guard_m: float | None = None
    wide_start_frame: int | None = None


def add_wide_args(parser):
    parser.add_argument("--wide-match", help="JSON innings checkpoint, history, bowler and Wide outcome")
    parser.add_argument("--waist-height-m", type=float, help="Reviewed upright waist height")
    parser.add_argument("--wide-guard-m", type=float, help="Normal stance centre from middle, positive right")
    parser.add_argument("--wide-start-frame", type=int, help="First in-play frame for MCC position history")
    parser.add_argument("--wide-profile", choices=LIMITS, default="t20i")
    parser.add_argument("--batter-height-m", type=float, help="Upright height to crown in metres")
    parser.add_argument("--shoulder-height-m", type=float, help="Upright shoulder height in metres")
    for phase in ("release", "crossing"):
        parser.add_argument(f"--{phase}-legs-m", type=float, nargs=2, metavar=("LEFT", "RIGHT"),
                            help="Outer leg edges in metres from middle, positive to camera right")
    parser.add_argument("--wide-release-frame", type=int, help="Reviewed zero-based release exposure")
    parser.add_argument("--short-balls-before", type=int, help="Prior fast short deliveries this over")
    parser.add_argument("--short-ball-limit", type=int, help="Override competition limit per over")
    parser.add_argument("--wide-passed", action="store_true", help="Confirmed passage past striker's wicket")
    parser.add_argument("--wide-body-contact", action="store_true", help="Striker touched ball before a fielder")
    parser.add_argument("--test-strict-leg", action="store_true", help="Test negative leg tactic or use of rough")


def validate_wide_args(parser, args):
    if args.review_mode not in ("wide","auto") and any(
            getattr(args, k) != default for k, default in asdict(WideOptions()).items()):
        parser.error("Wide options require --review wide or auto")
    if args.wide_passed and args.wicket_event == "delivered-ball":
        parser.error("A delivery breaking the wicket cannot be reviewed as passing it")
    if args.test_strict_leg and args.wide_profile != "test":
        parser.error("--test-strict-leg requires --wide-profile test")
    try:
        parse_match(args.wide_match, args.wide_profile, args.short_balls_before)
    except (ValueError, TypeError, RecursionError) as exc:
        parser.error(f"Invalid wide match record: {exc}")
    if args.wide_guard_m is not None and not -1.5 <= args.wide_guard_m <= 1.5:
        parser.error("Guard must be within 1.5 m of middle stump")
    if args.wide_start_frame is not None and (args.wide_profile != "mcc" or
            (args.wide_release_frame is not None and args.wide_start_frame > args.wide_release_frame)):
        parser.error("Wide start must be at or before release in the MCC profile")
    for key in ("short_balls_before", "short_ball_limit", "wide_release_frame", "wide_start_frame"):
        if getattr(args, key) is not None and getattr(args, key) < 0:
            parser.error(f"{key} cannot be negative")
    for edges in (args.release_legs_m, args.crossing_legs_m):
        if edges and not -float("inf") < edges[0] < edges[1] < float("inf"):
            parser.error("Leg edges must be finite, left then right")
    for value in (args.batter_height_m, args.shoulder_height_m, args.waist_height_m):
        if value is not None and not 0 < value < float("inf"):
            parser.error("Heights must be finite and positive")
    if args.batter_height_m and args.shoulder_height_m and args.shoulder_height_m >= args.batter_height_m:
        parser.error("Shoulders must be below the head")
    if args.waist_height_m and args.waist_height_m >= (args.shoulder_height_m or args.batter_height_m or float("inf")):
        parser.error("Waist must be below the shoulder and head")


def _compare(value, threshold, margin):
    if threshold is None or margin is None:
        return "unknown"
    if value - margin > threshold:
        return "outside"
    return "inside" if value + margin < threshold else "overlap"


def _vertical(point, person, options):
    z = point.xyz_m[2]
    height = options.batter_height_m or person.height_m
    shoulder = options.shoulder_height_m or person.shoulder_m
    def level(reference, reviewed):
        if point.margin_z_m is None:
            return "unknown"
        return _compare(z, reference, point.margin_z_m + BALL_RADIUS_M + (0 if reviewed else .12))
    head = level(height, options.batter_height_m)
    shoulders = level(shoulder, options.shoulder_height_m)
    short = True if "outside" in (head, shoulders) else False if shoulders == "inside" else None
    limit = options.short_ball_limit
    if limit is None:
        limit = LIMITS[options.wide_profile]
    prior = options.short_balls_before
    return dict(head_m=height, shoulder_m=shoulder, head=head, shoulders=shoulders,
                ball_height_m=z, margin_z_m=point.margin_z_m, short_ball=short,
                limit=limit, before=prior, over_limit=bool(short and limit is not None
                and prior is not None and prior >= limit))


def _horizontal(point, hand, guide, person, options):
    x = point.xyz_m[0]
    margin = point.margin_x_m + BALL_RADIUS_M
    leg_sign = 1 if hand == "RHB" else -1 if hand == "LHB" else None
    side = "unknown" if not leg_sign or abs(x) <= margin else "leg" if x*leg_sign > 0 else "off"
    release = options.release_legs_m or person.release
    crossing = options.crossing_legs_m or person.crossing
    strict = options.wide_profile in ("odi", "t20i") or options.test_strict_leg
    move = (sum(crossing)-sum(release))/2 if release and crossing else None
    guard = options.wide_guard_m if options.wide_guard_m is not None else person.guard_m
    positions = {i:(l,r) for i,l,r in person.samples if i < point.frame and
                 ((options.wide_profile == "mcc" and i >= (options.wide_start_frame or 0)) or
                  (person.release_frame is not None and person.release_frame < i))}
    if release:
        positions[person.release_frame if person.release_frame is not None else -1] = release
    if crossing:
        positions[point.frame] = crossing
    # Moving away cannot create a Wide. Moving toward the ball may bring it
    # within reach. Keep the fixed guide and the reach estimate distinct.
    direction = 1 if x > 0 else -1
    effective = guide
    history = []
    for i, pair in sorted(positions.items()):
        centre = sum(pair)/2
        effective = max(effective, guide + direction*centre, guide + direction*(centre-(guard or 0.)))
        if i >= 0:
            history.append((i, effective))
    behind = "unknown"
    if strict and side == "leg":
        history = []
        effective = PROTECTED
        if release and crossing:
            edge = max(leg_sign * v for pair in (release, crossing) for v in pair)
            pad = 0 if options.release_legs_m and options.crossing_legs_m else .09
            behind = _compare(abs(x), edge, margin + pad)
            effective = max(PROTECTED, edge)
    fixed = PROTECTED if strict and side == "leg" else guide
    line = _compare(abs(x), fixed, margin)
    return dict(side=side, line=line, leg_sign=leg_sign, movement_x_m=move, guide_m=guide,
                guard_m=guard, guide_history=history, fixed_guide_m=fixed,
                release_shift_m=sum(release)/2-guard if release and guard is not None else None,
                fixed_gap_m=abs(x)-BALL_RADIUS_M-fixed, adjusted_gap_m=abs(x)-BALL_RADIUS_M-effective,
                effective_guide_m=effective, protected_m=PROTECTED if strict else None,
                behind_legs=behind, release_legs_m=release, crossing_legs_m=crossing,
                reach_line=_compare(abs(x), effective, margin))


def wide(ev, facts, guide, person=Batter(), options=WideOptions(), *, provisional=False,
         observed_passage=False, full_toss=False):
    match = parse_match(options.wide_match, options.wide_profile, options.short_balls_before)
    if match:
        options = replace(options, short_balls_before=match[0].short_balls)
    details = dict(profile=options.wide_profile, batter=asdict(person), options=asdict(options),
                   provisional=provisional, full_toss=full_toss)

    def result(status, decision, *reasons):
        if decision == "WIDE":
            details["scoring"] = dict(penalty_runs=1, counts_in_over=False, ball_remains_live=True)
        report = dict(status=status, decision=decision, reasons=list(reasons), **details)
        apply_match(report, match)
        return report

    if facts.delivery == "no-ball":
        return result("excluded", "NOT WIDE", "No-ball overrides Wide")
    if facts.first_contact in ("bat", "pad", "simultaneous") or options.wide_body_contact:
        return result("excluded", "NOT WIDE", "Reviewed striker contact before fielder")
    if facts.wicket_event == "delivered-ball":
        return result("excluded", "NOT WIDE", "Delivery broke the striker's wicket")
    if ev.issues:
        return result("unavailable", None, *ev.issues)
    if ev.passage is None:
        return result("withheld", None, ev.passage_issue)
    p = ev.passage
    h = _horizontal(p, facts.hand or person.hand_estimate, guide, person, options)
    details["hand_source"] = "reviewed" if facts.hand else "estimated" if person.hand_estimate else "unknown"
    v = _vertical(p, person, options)
    details.update(h, frame=p.frame, height=v)
    reviewed_short = match[2].get("short") if match and match[2] else None
    if full_toss:
        v.update(short_ball=False, over_limit=False, waist_m=options.waist_height_m,
                 waist=_compare(p.xyz_m[2], options.waist_height_m,
                                None if p.margin_z_m is None else p.margin_z_m + BALL_RADIUS_M))
        details["type"] = "full_toss"
        # This screen uses provisional airborne evidence. A front-foot review
        # neither establishes nor rules out a waist-high full toss.
        details["high_full_toss"] = dict(
            status={"outside": "candidate", "inside": "below"}.get(v["waist"], "withheld"),
            decision=None, height_m=p.xyz_m[2], waist_m=options.waist_height_m,
            margin_m=None if p.margin_z_m is None else p.margin_z_m + BALL_RADIUS_M,
            comparison=v["waist"])
        if v["waist"] != "inside":
            return result("withheld", None, "Possible full toss, check waist height and overriding no-ball")
    if ev.deflection or ev.contact != "unresolved" or (ev.wicket and ev.wicket.motion_frame is not None):
        return result("withheld", None, "Check possible contact or wicket movement")
    if reviewed_short is not None:
        if v["short_ball"] is not None and reviewed_short != v["short_ball"]:
            return result("withheld", None, "Resolve conflicting short-ball flag and measured height")
        v.update(short_ball=reviewed_short, over_limit=bool(reviewed_short and v["limit"] is not None
                 and v["before"] is not None and v["before"] >= v["limit"]))
    if v["over_limit"]:
        if not provisional and (reviewed_short or (options.shoulder_height_m and v["shoulders"] == "outside")
                                or (options.batter_height_m and v["head"] == "outside")):
            return result("excluded", "NOT WIDE", "Short-ball quota exceeded, review overriding no-ball")
        return result("withheld", None, "Possible short-ball quota violation, verify height")
    reasons = []
    if provisional:
        reasons.append("Image track only, verify crease timing and calibration")
    if facts.delivery != "legal":
        reasons.append("Confirm delivery legality including short-ball quota")
    if facts.first_contact != "none":
        reasons.append("Confirm no bat or body contact before fielder")
    if (v["limit"] is not None and v["before"] is not None and v["before"] >= v["limit"]
            and v["short_ball"] is None):
        reasons.append("Quota used, verify upright shoulder height")
    if v["limit"] is not None and v["before"] is None and v["short_ball"] is True:
        reasons.append("Confirm prior short-ball count")
    if not full_toss and v["head"] == "outside":
        details["type"] = "height"
        if not options.batter_height_m:
            reasons.append("Verify upright height")
        if not options.wide_passed and facts.wide_reach != "beyond" and not observed_passage:
            reasons.append("Confirm passage past the wicket")
        if reasons:
            return result("candidate", None, *reasons)
        return result("reviewed", "WIDE", "Bounced delivery cleared upright head height")

    if not full_toss:
        details["type"] = h["side"]
    low = p.margin_z_m is not None and p.xyz_m[2]+p.margin_z_m+BALL_RADIUS_M < STUMP_HEIGHT
    if not full_toss and not low and v["limit"] is not None and v["short_ball"] is None and v["before"] is None:
        reasons.append("Verify shoulder height or available short-ball quota")
    if facts.wide_reach == "within":
        if provisional:
            return result("withheld", None, "Within reviewed reach, height unverified")
        if v["head"] == "overlap":
            return result("withheld", None, "Head height overlaps the uncertainty interval")
        if not low and (v["head"] == "unknown" or not options.batter_height_m):
            return result("withheld", None, "Verify upright head height before excluding a height Wide")
        return result("reviewed", "NOT WIDE", "Reviewed within normal reach")
    if abs(p.xyz_m[0]) - p.margin_x_m - BALL_RADIUS_M <= WICKET_OUTER_HALF_W:
        return result("withheld", None, "Check upright head height, lateral margin overlaps wicket")
    if not facts.hand:
        reasons.append("Confirm batting hand")
    if facts.wide_reach != "beyond":
        reasons.append("Confirm passage and normal stroke reach including movement")
    if h["side"] == "leg" and h["protected_m"]:
        if (facts.hand and h["line"] == "inside" and v["head"] == "inside" and not provisional
                and (options.batter_height_m or low)):
            return result("excluded", "NOT WIDE", "Inside protected marker and below upright head height")
        if h["line"] != "outside" or h["behind_legs"] in ("inside", "overlap"):
            return result("withheld", None, "Inside or overlapping protected marker or batter's legs")
        if h["behind_legs"] == "unknown":
            reasons.append("Verify leg edges at release and crease")
    elif h["reach_line"] != "outside":
        if facts.wide_reach != "beyond" or h["reach_line"] == "overlap":
            return result("withheld", None, "Inside or overlapping movement-adjusted guide", *reasons)
        if h["line"] == "outside":
            return result("withheld", None, "Movement conflicts with reviewed reach")
    if reasons:
        return result("candidate", None, *reasons)
    return result("reviewed", "WIDE", "Reviewed passage beyond normal stroke reach")
