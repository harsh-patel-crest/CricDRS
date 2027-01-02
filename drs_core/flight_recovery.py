"""Recover turns directly from frame detections, independent of the longest 2D chain."""
import cv2
import numpy as np

from .ball_recovery import detector_hits, merge_hits, motion_blobs, temporal_difference
from .elevated import anchored_fit, plane_map, stabilize, turns
from .metrology import BALL_RADIUS_M, TrackingUnavailable
from .observed_velocity import retry_visual_fit
from .physics_drs import DETECTOR_SOURCES, MAX_OBSERVATION_GAP


def continuous(cal, start, end):
    return (all(cal["valid_pose"][start:end+1]) and
            not any(start < i <= end for i in cal.get("motion_breaks", ())))


def ground_point(point, cal):
    """A bounce hypothesis, never a depth measurement for an airborne ball."""
    plane = plane_map(cal, point["frame"])
    q = np.linalg.solve(plane, [point["u"], point["v"], 1.])
    if q[2] <= 0:
        return None
    x, y = q[:2]/q[2]
    diameter = 2*BALL_RADIUS_M*cal["K"][0, 0]*q[2]
    if abs(x) > 2 or not 3 <= y <= cal["pitch_length_m"]-.3 or diameter < 3:
        return None
    return np.array([x, y, BALL_RADIUS_M]), float(diameter)


def _xy(p):
    return np.array([p["u"], p["v"]])


def _map(pixel, origin, destination):
    q = destination @ np.linalg.solve(origin, np.r_[pixel, 1.])
    return q[:2]/q[2]


def incoming_paths(candidates, cal, timing):
    """Grow a small beam backwards from each plausible low point.

    The first branch follows the incoming velocity, so deflections after
    the bounce cannot remove the final descending observation.
    """
    times = timing["t_true"]
    rows = {i: [p for p in row if p["source"] in DETECTOR_SOURCES and p["conf"] >= .02]
            for i, row in candidates.items() if cal["valid_pose"][i] and not timing["is_dup"][i]}
    planes = {i: plane_map(cal, i) for i in rows}
    ranked = []
    for end, options in rows.items():
        for seed in options:
            ground = ground_point(seed, cal)
            if ground is None:
                continue
            _, size = ground
            beam = [(0., [seed], [_xy(seed)])]
            best = None
            for i in sorted((j for j in rows if 0 < times[end]-times[j] <= 1.1), reverse=True):
                if not continuous(cal, i, end):
                    break
                next_beam = []
                mapped = [(_map(_xy(p), planes[i], planes[end]), p) for p in rows[i]]
                for score, path, coords in beam:
                    dt = times[path[-1]["frame"]]-times[i]
                    if dt > MAX_OBSERVATION_GAP+1e-6:
                        continue
                    next_beam.append((score-.35, path, coords))
                    if len(path) >= 2:
                        previous = times[path[-2]["frame"]]-times[path[-1]["frame"]]
                        predicted = coords[-1]+(coords[-1]-coords[-2])*dt/previous
                    for pixel, point in mapped:
                        delta = coords[-1]-pixel
                        if len(path) == 1:
                            if delta[1] < .22*size or abs(delta[0]) > 1.8*delta[1]:
                                continue
                            error = 0.
                        else:
                            error = np.linalg.norm(predicted-pixel)
                        tolerance = max(4., .85*size)*(1+max(0., dt*timing["effective_fps"]-1))
                        if error > tolerance or np.linalg.norm(delta) > size*(1.5+120*dt):
                            continue
                        merit = score+1+float(point["conf"])-error/tolerance
                        next_beam.append((merit, path+[point], coords+[pixel]))
                beam = sorted(next_beam, key=lambda option: -option[0])[:5]
                if not beam:
                    break
                score, path, coords = beam[0]
                if (len(path) >= 6 and times[end]-times[i] >= .12
                        and coords[0][1]-coords[3][1] >= size
                        and (best is None or score > best[0])):
                    best = (score, path[::-1], size)
            if best:
                ranked.append(best)
    return sorted(ranked, key=lambda option: -option[0])


def _search(frames, cal, timing, perc, index, center, diameter, report, refine=False):
    """Reinspect original pixels at native and ball-size-dependent network scales."""
    x, y = np.rint(center).astype(int)
    # Recheck a localized motion blob with less background and a larger
    # network-scale ball. Keep the crop aligned to half a network stride.
    if refine:
        radius = int(np.clip(16*round(5*diameter/16), 48, 160))
    else:
        radius = int(np.clip(round(8*diameter), 56, 192))
    left, top = max(0, int(x)-radius), max(0, int(y)-radius)
    right, bottom = min(cal["W"], int(x)+radius), min(cal["H"], int(y)+radius)
    if min(right-left, bottom-top) < 16:
        return []
    rect = (left, top, right, bottom)
    patch = frames[index][top:bottom, left:right]
    diff = temporal_difference(frames, cal, timing, index, rect)
    hits = motion_blobs(patch, diff, rect, diameter, index)
    scales = []
    if perc is not None:
        target_size = 48 if refine else 32
        magnification = int(np.clip(round(target_size/diameter), 2, 4))
        for scale in ([magnification] if refine else [1, magnification]):
            if scale*max(patch.shape[:2]) <= 1024:
                args = (perc, patch, rect, scale, diameter, index, diff)
                hits.extend(detector_hits(*args, frames=frames, cal=cal, timing=timing)
                            if getattr(perc, "ball_input", "rgb") == "3frame"
                            else detector_hits(*args))
                scales.append(scale)
    hits = merge_hits(hits, diameter)
    report.setdefault("turn_search", []).append(dict(
        frame=index, rect=list(rect), scales=scales,
        candidates=[dict(u=float(p["u"]), v=float(p["v"]), source=p["source"],
                         conf=float(p["conf"])) for p in hits]))
    return hits


def recover_observations(track, frames, cal, timing, perc, report, k_d):
    """Recheck short holes against source pixels, never extend a track past its endpoint."""
    from .physics_drs import integrate_rk4_drag, project_per_frame

    t = timing["t_true"]
    turn = track["t_bounce_abs"]
    occupied = {p["frame"] for p in track["inliers"] if 0 <= p["err_px"] <= 7}
    anchors = sorted({p["frame"] for p in track["inliers"] if p["source"] in DETECTOR_SOURCES
                      and 0 <= p["err_px"] <= 7 and p["frame"] <= track["impact_frame"]
                      and not timing["is_dup"][p["frame"]]})
    recovered = []
    for lo, hi in zip(anchors, anchors[1:]):
        if (hi == lo+1 or t[hi] <= turn or not continuous(cal, lo, hi)
                or not 0 < t[hi]-t[lo] <= MAX_OBSERVATION_GAP + 1e-6):
            continue
        for i in range(lo+1, hi):
            if i in occupied or timing["is_dup"][i] or t[i] < turn:
                continue
            pos, _ = integrate_rk4_drag(np.array(track["r_bounce"]), np.array(track["v1"]),
                                        np.array([t[i]-turn]), k_d=k_d)
            depth = cv2.Rodrigues(cal["rvecs"][i])[0][2] @ pos[0] + cal["tvecs"][i].ravel()[2]
            if depth <= 0:
                continue
            size = 2*BALL_RADIUS_M*cal["K"][0, 0]/depth
            center = project_per_frame(pos, [i], cal)[0]
            hits = _search(frames, cal, timing, perc, i, center, size, report)
            close = [p for p in hits if p["source"] in DETECTOR_SOURCES
                     and np.linalg.norm(_xy(p)-center) <= np.clip(.65*size, 3, 7)]
            if len(close) != 1 or not close[0].get("moving") or close[0]["conf"] < .15:
                continue
            p = close[0]
            recovered.append(dict(frame=i, u=float(p["u"]), v=float(p["v"]), source=p["source"],
                                  conf=float(p["conf"]), bracket=[lo, hi],
                                  err_px=float(np.linalg.norm(_xy(p)-center))))
    return recovered


def _flow_hit(frames, left, right, index, candidates, size):
    """Require both adjacent observations to track to the same measured blob."""
    if not candidates:
        return None
    target = cv2.cvtColor(frames[index], cv2.COLOR_BGR2GRAY)
    radius = max(5, round(.65*size))
    options = dict(winSize=(2*radius+1,)*2, maxLevel=1,
                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    verified = []
    for hit in candidates:
        pixel = _xy(hit).astype(np.float32).reshape(1, 1, 2)
        for anchor in (left, right):
            source = cv2.cvtColor(frames[anchor["frame"]], cv2.COLOR_BGR2GRAY)
            start = _xy(anchor).astype(np.float32).reshape(1, 1, 2)
            found, ok, _ = cv2.calcOpticalFlowPyrLK(source, target, start, pixel.copy(), **options)
            if not ok.item() or np.linalg.norm(found-pixel) > max(2., .35*size):
                break
            back, ok, _ = cv2.calcOpticalFlowPyrLK(target, source, found, start.copy(), **options)
            if not ok.item() or np.linalg.norm(back-start) > max(1.5, .2*size):
                break
        else:
            verified.append(hit)
    if len(verified) == 1:
        return dict(verified[0], flow_verified=True)


def bridge_pixels(frames, cal, timing, perc, left, right, size, report):
    """Fill at most two missed exposures bounded by detections on the same arc."""
    lo, hi = left["frame"], right["frame"]
    times = timing["t_true"]
    missing = [i for i in range(lo+1, hi) if not timing["is_dup"][i]]
    if (not 1 <= len(missing) <= 2 or not continuous(cal, lo, hi)
            or not 0 < times[hi]-times[lo] <= .14
            or any(p["source"] not in DETECTOR_SOURCES or timing["is_dup"][p["frame"]]
                   for p in (left, right))):
        return []
    xy, ref = stabilize([left, right], cal)
    if xy is None:
        return []
    result = []
    for i in missing:
        fraction = (times[i]-times[lo])/(times[hi]-times[lo])
        center = _map(xy[0]+fraction*(xy[1]-xy[0]), ref, plane_map(cal, i))
        hits = _search(frames, cal, timing, perc, i, center, size, report)
        close = [p for p in hits if np.linalg.norm(_xy(p)-center) < max(3., .65*size)]
        hit = _flow_hit(frames, left, right, i, close, size)
        if hit is not None:
            if hit["source"] not in DETECTOR_SOURCES:
                hit = dict(hit, source="incoming_motion", bracket=[lo, hi])
            result.append(hit)
    return result


def departures(frames, cal, timing, first, perc, incoming, size, report):
    """Trace rising branches without carrying a velocity prediction through contact."""
    times = timing["t_true"]
    last = incoming[-1]["frame"]
    before = incoming[-2]["frame"]
    xy, ref = stabilize(incoming[-2:], cal)
    if xy is None:
        return []
    delta = (xy[-1]-xy[0])/(times[last]-times[before])
    origin = xy[-1]
    # Reversal is a search prior only. Refit using the observed velocities.
    initial = np.array([delta[0], -delta[1]])
    beam = [(0., [], initial, origin, last)]
    completed = []
    misses = 0
    for i in range(last+1, min(len(frames), timing.get("delivery_end", len(frames)-1)+1)):
        if not continuous(cal, last, i) or times[i]-times[last] > .45:
            break
        if timing["is_dup"][i]:
            continue
        plane = plane_map(cal, i)
        next_beam = []
        for score, run, velocity, previous, index in beam:
            dt = times[i]-times[index]
            if not 0 < dt <= MAX_OBSERVATION_GAP+1e-6:
                continue
            target = previous+dt*velocity
            tolerance = max(5., size*(1.05 if run else 1.7))
            if len(run) < 2:
                # The first interval may straddle ground contact. Its average
                # vertical speed can be close to zero even for a fast rebound.
                tolerance = max(tolerance, 105.*dt*size)

            def matches(rows):
                for point in rows:
                    if point["source"] not in DETECTOR_SOURCES | {"recovery_motion"}:
                        continue
                    if not .3*size <= max(point.get("bw", size), point.get("bh", size)) <= 2.8*size:
                        continue
                    pixel = _map(_xy(point), plane, ref)
                    error = np.linalg.norm(pixel-target)
                    rising = pixel[1] < previous[1]-.15*size
                    level_turn = not run and abs(pixel[1]-previous[1]) <= .4*size
                    if (error <= tolerance and (rising or level_turn)
                            and abs(pixel[0]-target[0]) <= max(5., size*(.65+dt*18))):
                        yield error, point, pixel

            choices = list(matches(first.get(i, [])))
            if not choices and misses < 3 and not next_beam and len(run) < 3:
                misses += 1
                center = _map(target, ref, plane)
                choices = list(matches(_search(frames, cal, timing, perc, i, center, size, report)))
                # Tighten the crop around measured motion instead of lowering
                # the confidence threshold over the whole frame.
                if len(choices) == 1 and choices[0][1]["source"] == "recovery_motion" and perc:
                    motion = choices[0][1]
                    refined = _search(frames, cal, timing, perc, i, _xy(motion), size, report,
                                      refine=True)
                    confirmed = [dict(p, motion_confirmed=True) for p in refined
                                 if p["source"] in DETECTOR_SOURCES
                                 and np.linalg.norm(_xy(p)-_xy(motion)) <= .5*size]
                    choices = list(matches(merge_hits([motion]+confirmed, size)))
            for error, point, pixel in choices:
                speed = (pixel-previous)/dt
                merit = score+1.+point["conf"]-.5*error/tolerance
                branch = run+[point]
                next_beam.append((merit, branch, speed, pixel, i))
                if len(branch) > 1 or pixel[1] < origin[1]-.15*size:
                    completed.append((merit, branch))
            if not choices and dt < MAX_OBSERVATION_GAP:
                next_beam.append((score-.5, run, velocity, previous, index))
        beam = sorted(next_beam, key=lambda item: -item[0])[:3]
        if not beam:
            break
    return [run for _, run in sorted(completed, key=lambda item: -item[0])
            if run[-1]["source"] in DETECTOR_SOURCES]


def _fill_incoming(frames, cal, timing, perc, path, size, report):
    result = [path[0]]
    for a, b in zip(path, path[1:]):
        result.extend(bridge_pixels(frames, cal, timing, perc, a, b, size, report))
        result.append(b)
    return result


def recover_flight(frames, cal, timing, first, perc, solver, report, allow_estimated, visual=None):
    """Try independent bounce seeds after ordinary tracking and retries failed."""
    from .short_flight import estimate_flight
    if cal.get("alignment_only"):
        return None, None
    length = solver.pitch_length_m
    review = None
    from .delivery_window import same_approach
    paths = incoming_paths(first, cal, timing)
    eligible = [entry for entry in paths if same_approach(entry[1], timing["t_true"], report)]
    if len(eligible) < len(paths):
        report["disjoint_paths_rejected"] = len(paths)-len(eligible)
    seeds = [(score, path, size, []) for score, path, size in eligible[:4]]
    def _log_rejection(**entry):
        report.setdefault("turn_rejections", []).append(entry)

    if visual and len(visual["incoming"]) >= 5:
        path, post = visual["incoming"], visual["outgoing"]
        end = (post or path)[-1]["frame"]
        if not same_approach(path, timing["t_true"], report):
            _log_rejection(stage="visual_seed", reason="outside_delivery_window",
                           seed_frame=int(path[-1]["frame"]))
        elif not continuous(cal, path[0]["frame"], end):
            _log_rejection(stage="visual_seed", reason="discontinuous_pose",
                           seed_frame=int(path[-1]["frame"]))
        else:
            ground = ground_point(path[-1], cal)
            if ground is None:
                _log_rejection(stage="visual_seed", reason="no_ground_point",
                               seed_frame=int(path[-1]["frame"]))
            else:
                seeds.insert(0, (sum(1+p["conf"] for p in path), path, ground[1], post))
                report["visual_seed_frame"] = int(path[-1]["frame"])
    for score, path, size, reverse in seeds:
        lead = _fill_incoming(frames, cal, timing, perc, path, size, report)
        branches = departures(frames, cal, timing, first, perc, lead, size, report)
        trials = ([reverse] if reverse else []) + branches[:4]
        seed_frame = int(lead[-1]["frame"])
        for run in trials:
            run_kind = "visual" if run is reverse else "branch"
            chain = lead + run
            # The last descending sample may be just before, exactly at,
            # or just after the actual bounce.
            local_rejects = []
            candidates = [item for item in turns(chain, cal, timing, length, rejections=local_rejects)
                          if abs(item[0]-len(lead)) <= 1]
            for entry in local_rejects:
                if entry["split"] is None or abs(entry["split"] - len(lead)) <= 1:
                    _log_rejection(**entry, seed_frame=seed_frame, run_kind=run_kind)
            if not candidates:
                _log_rejection(stage="no_turns", reason="no_candidate_near_seed",
                               seed_frame=seed_frame, run_kind=run_kind,
                               lead_len=len(lead), run_len=len(run))
            visual_retries = 0
            for split, hit, bounce, error in sorted(candidates, key=lambda item: item[3]):
                post = [p for p in run if timing["t_true"][p["frame"]] > hit+.005]
                post_det_n = sum(p["source"] in DETECTOR_SOURCES for p in post)
                if post_det_n >= 3:
                    pre = anchored_fit(chain[:split], hit, bounce, cal, timing, solver)
                    if pre is not None:
                        trial = {p["frame"]: [p] for p in chain}
                        try:
                            fit = solver.fit_joint_drs(dict(pre, full_chain=chain), trial, cal, timing)
                        except TrackingUnavailable as exc:
                            report["turn_fit_failure"] = str(exc)
                            _log_rejection(stage="fit_joint_drs", reason=str(exc),
                                           split=int(split), seed_frame=seed_frame, run_kind=run_kind)
                        else:
                            if run is reverse:
                                report["visual_joint_recovery"] = True
                            report["independent_turn"] = int(lead[-1]["frame"])
                            return fit, None
                    else:
                        _log_rejection(stage="anchored_fit", reason="returned_none",
                                       split=int(split), seed_frame=seed_frame, run_kind=run_kind)
                else:
                    _log_rejection(stage="post_count", reason="fewer_than_3_post_detectors",
                                   split=int(split), post_det=int(post_det_n),
                                   seed_frame=seed_frame, run_kind=run_kind)
                if run is reverse and visual_retries < 3:
                    chain_post = [p for p in chain[split:]
                                  if timing["t_true"][p["frame"]] > hit + .005]
                    chain_post_det_n = sum(p["source"] in DETECTOR_SOURCES for p in chain_post)
                    if chain_post_det_n >= 3:
                        visual_retries += 1
                        fit = retry_visual_fit(chain, split, hit, bounce, cal, timing, solver)
                        if fit is not None:
                            report.pop("turn_fit_failure", None)
                            report["visual_joint_recovery"] = True
                            report["observed_velocity_recovery"] = True
                            report["independent_turn"] = int(lead[-1]["frame"])
                            return fit, None
                        _log_rejection(stage="retry_visual_fit", reason="returned_none",
                                       split=int(split), seed_frame=seed_frame, run_kind=run_kind)
                    else:
                        _log_rejection(stage="retry_visual_fit", reason="fewer_than_3_post_detectors",
                                       split=int(split), post_det=int(chain_post_det_n),
                                       seed_frame=seed_frame, run_kind=run_kind)
                if allow_estimated and post and (review is None or score+len(post) > review[0]):
                    estimate = estimate_flight(lead, post, hit, bounce, cal, timing, solver)
                    if estimate:
                        review = score+len(post), estimate
        # A single departure cannot establish a sub-frame turn. Treat the
        # last measured low point as a provisional ground contact for review.
        if allow_estimated and trials and review is None and len(trials[0]) in (1, 2):
            hit = timing["t_true"][lead[-1]["frame"]]
            bounce, _ = ground_point(lead[-1], cal)
            estimate = estimate_flight(lead, trials[0], hit, bounce, cal, timing, solver)
            if estimate:
                review = score+len(trials[0]), estimate
    return None, review[1] if review else None
