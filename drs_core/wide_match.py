"""Stateless innings reducer. Only a reviewed Wide may advance the current ball."""
from dataclasses import asdict, dataclass, replace
import json


@dataclass(frozen=True)
class Score:
    runs: int = 0
    wickets: int = 0
    wides: int = 0
    legal_balls: int = 0
    short_balls: int | None = 0
    free_hit: bool = False
    bowlers: dict | None = None
    target: int | None = None


def _fields(data, names):
    if not isinstance(data, dict) or set(data) - set(names):
        raise ValueError(f"Expected an object with fields from {', '.join(names)}")


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Match counts must be non-negative integers")
    return value


def _bowler(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Supply a bowler name")
    return name


def _validate(score):
    for name in ("runs", "wickets", "wides", "legal_balls"):
        _count(getattr(score, name))
    if score.short_balls is not None:
        _count(score.short_balls)
    if score.target is not None and _count(score.target) == 0:
        raise ValueError("The winning target must be positive")
    if (score.wides > score.runs or score.wickets > 10 or type(score.free_hit) is not bool
            or not isinstance(score.bowlers, (dict, type(None)))):
        raise ValueError("Invalid innings score")
    ledger = score.bowlers or {}
    for name in ledger:
        _bowler(name)
    if sum(_count(v) for v in ledger.values()) > score.runs:
        raise ValueError("Bowler debits exceed team runs")


def _advance(score, bowler, kind, runs, debit, wicket, short, profile):
    if score.wickets >= 10 or (score.target is not None and score.runs >= score.target):
        raise ValueError("Innings already closed")
    if type(wicket) is not bool or (short is not None and type(short) is not bool):
        raise ValueError("Invalid wicket or short-ball flag")
    if kind not in ("legal", "wide", "no-ball") or debit > runs or (kind != "legal" and debit < 1):
        raise ValueError("Invalid delivery type or debit")
    balls = score.legal_balls + int(kind == "legal")
    count = None if short is None or score.short_balls is None else score.short_balls + int(short)
    if kind == "legal" and balls % 6 == 0:
        count = 0
    ledger = dict(score.bowlers or {})
    ledger[bowler] = ledger.get(bowler, 0) + debit
    free = profile in ("odi", "t20i") and (kind == "no-ball" or (score.free_hit and kind == "wide"))
    return Score(score.runs + runs, score.wickets + int(wicket),
                 score.wides + (debit if kind == "wide" else 0), balls, count, free, ledger, score.target)


def parse_match(raw, profile, prior):
    """Load a trusted checkpoint, replay intervening scored balls, validate this outcome."""
    if raw is None:
        return None
    data = json.loads(raw)
    _fields(data, ("before", "history", "bowler", "outcome"))
    initial = data.get("before", {})
    _fields(initial, Score.__annotations__)
    score = Score(**initial)
    _validate(score)
    if initial.keys() - {"target"} and "short_balls" not in initial:
        score = replace(score, short_balls=None)
    history = data.get("history", [])
    if not isinstance(history, list):
        raise ValueError("History must be a list of scored deliveries")
    for item in history:
        _fields(item, ("bowler", "kind", "runs", "debit", "wicket", "short"))
        score = _advance(score, _bowler(item.get("bowler")), item.get("kind"),
                         _count(item.get("runs")), _count(item.get("debit")),
                         item.get("wicket", False), item.get("short"), profile)
    if (score.wickets >= 10 or (score.target is not None and score.runs >= score.target)
            or (score.free_hit and profile not in ("odi", "t20i"))):
        raise ValueError("Invalid innings or free-hit state")
    if prior is not None:
        if score.short_balls not in (prior, None):
            raise ValueError("Prior short-ball count conflicts with match history")
        score = replace(score, short_balls=prior)
    outcome = data.get("outcome")
    bowler = _bowler(data.get("bowler"))
    if outcome is not None:
        _fields(outcome, ("completed", "boundary", "penalty", "dismissal", "short", "overthrow"))
        boundary = _count(outcome.get("boundary", 0))
        completed = _count(outcome.get("completed", 0))
        overthrow = outcome.get("overthrow", False)
        if (boundary not in (0,4) or type(overthrow) is not bool or (overthrow and not boundary)
                or _count(outcome.get("penalty", 0)) % 5):
            raise ValueError("Invalid Wide boundary, overthrow or separate penalty")
        if "short" in outcome and type(outcome["short"]) is not bool:
            raise ValueError("Short must be a boolean")
        dismissal = outcome.get("dismissal")
        allowed = ["run-out", "obstructing-field"]
        if not score.free_hit:
            allowed += ["stumped", "hit-wicket"]
        if dismissal is not None and (dismissal not in allowed or boundary or
                                     (completed and dismissal in ("stumped","hit-wicket"))):
            raise ValueError("Invalid dismissal or runs for this Wide")
    return score, bowler, outcome


def apply_match(report, match):
    if not match:
        return
    score, bowler, outcome = match
    record = report["match"] = dict(before=asdict(score), bowler=bowler, applied=False)
    if report["decision"] != "WIDE" or outcome is None:
        return
    height = report["height"]
    short = height["short_ball"]
    if "short" in outcome:
        if short is not None and outcome["short"] != short:
            record["issue"] = "Short-ball flag conflicts with height evidence"
            return
        short = outcome["short"]
    if short and height["limit"] is not None and (
            score.short_balls is None or score.short_balls >= height["limit"]):
        record["issue"] = "Review short-ball quota before scoring"
        return
    completed, boundary = outcome.get("completed", 0), outcome.get("boundary", 0)
    dismissal = outcome.get("dismissal")
    # The automatic run may itself end a chase before a stumping or boundary.
    needed = None if score.target is None else score.target-score.runs
    if needed is not None and completed+1 >= needed:
        completed, boundary, dismissal = needed-1, 0, None
    extra = completed + boundary if outcome.get("overthrow") else max(completed, boundary)
    wides = 1 + extra
    total = wides + outcome.get("penalty", 0)
    after = _advance(score, bowler, "wide", total, wides, dismissal is not None, short, report["profile"])
    closed = after.wickets == 10 or (after.target is not None and after.runs >= after.target)
    if closed:
        after = replace(after,free_hit=False)
    report["scoring"].update(wide_runs=wides, team_runs=total, bowler_debit=wides,
                             dismissal=dismissal, next_free_hit=after.free_hit)
    record.update(after=asdict(after), applied=True, innings_closed=closed,
                  over=f"{after.legal_balls//6}.{after.legal_balls%6}")
