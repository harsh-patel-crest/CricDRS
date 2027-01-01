"""Identity-preserving observations for two wickets and eight crease intersections."""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .creases import OFFSET, HALF_WIDTH, world_corners, _fit
from .metrology import STUMP_HEIGHT, icc_stump_world_points
from .partial_lines import partial_corners, middle_base, popping_corners

# Indices 0..11 preserve the model channel order. 12..19 follow world_corners.
NAMES = tuple(
    f"{end}.{side}.{part}"
    for end in ("batter", "bowler")
    for side in ("left", "middle", "right")
    for part in ("base", "top")
) + tuple(
    f"{end}.{line}.{side}"
    for end in ("batter", "bowler")
    for line in ("popping", "bowling")
    for side in ("left", "right")
)
BATTER = frozenset((*range(6), *range(12, 16)))


def world_points(length):
    return np.vstack((icc_stump_world_points(length), world_corners(length, True),
                      world_corners(length, False)))


@dataclass(frozen=True)
class Observation:
    xy: np.ndarray
    weight: float
    source: str
    frames: tuple
    return_slope: float | None = None


def _paint_observations(lines, index, h):
    result = {}
    for key, point in lines.items():
        weight = min(1., point.support/6.) / (1. + point.gap/(.025*h))
        result[key] = Observation(point.xy, weight, "line_intersection", (index,), point.return_slope)
    return result


def filter_impossible_stumps(pts, confidence, h, w):
    """Drop physically impossible stump detections without mutating cached outputs.

    Removes inverted base/top pairs, far stumps appearing as tall as near stumps,
    far bases sitting at near-wicket depth, and gross horizontal base/top splits.
    """
    del w
    pts = np.asarray(pts, float).copy()
    conf = np.asarray(confidence, float).copy()
    if pts.shape != (12, 2) or conf.shape != (12,):
        return pts, conf
    valid_xy = np.isfinite(pts).all(axis=1) & np.isfinite(conf)
    conf[~valid_xy] = 0.0
    out_conf = conf.copy()
    near_h = []
    for k in (6, 8, 10):
        dy = pts[k, 1] - pts[k+1, 1]
        if conf[k] >= .40 and conf[k+1] >= .40 and dy > .04*h:
            if abs(pts[k, 0] - pts[k+1, 0]) < .35*dy + 6.:
                near_h.append(dy)
    med_near_h = float(np.median(near_h)) if len(near_h) >= 2 else None
    near_tops = [pts[k+1, 1] for k in (6, 8, 10) if conf[k+1] >= .40]
    near_bases = [pts[k, 1] for k in (6, 8, 10) if conf[k] >= .40]
    med_near_top_y = float(np.median(near_tops)) if len(near_tops) >= 2 else None
    med_near_base_y = float(np.median(near_bases)) if len(near_bases) >= 2 else None
    # On telephoto broadcast footage (>~115m away, near stumps <8% of frame height),
    # far stumps legitimately exceed 0.85x near height; only tighten on close cameras.
    far_height_limit = .85 if (med_near_h is not None and med_near_h >= .08*h) else .99
    for start, other_h in ((0, med_near_h), (6, None)):
        tops_y = [pts[k+1, 1] for k in range(start, start+6, 2) if conf[k+1] >= .40]
        bases_y = [pts[k, 1] for k in range(start, start+6, 2) if conf[k] >= .40]
        m_top_y = float(np.median(tops_y)) if len(tops_y) >= 2 else None
        m_base_y = float(np.median(bases_y)) if len(bases_y) >= 2 else None
        for k in range(start, start+6, 2):
            if conf[k] < .40 or conf[k+1] < .40:
                continue
            dy = pts[k, 1] - pts[k+1, 1]
            dx = abs(pts[k, 0] - pts[k+1, 0])
            if dy <= 2.0:
                b_bad = m_base_y is not None and abs(pts[k, 1] - m_base_y) > .03*h
                t_bad = m_top_y is not None and abs(pts[k+1, 1] - m_top_y) > .03*h
                if b_bad and not t_bad:
                    out_conf[k] = 0.0
                elif t_bad and not b_bad:
                    out_conf[k+1] = 0.0
                else:
                    out_conf[k] = out_conf[k+1] = 0.0
            elif other_h is not None and dy > far_height_limit*other_h:
                if med_near_top_y is not None and abs(pts[k+1, 1] - med_near_top_y) < .25*other_h:
                    out_conf[k+1] = 0.0
                elif m_top_y is not None and abs(pts[k+1, 1] - m_top_y) > .15*other_h:
                    out_conf[k+1] = 0.0
                elif m_base_y is not None and abs(pts[k, 1] - m_base_y) > .15*other_h:
                    out_conf[k] = 0.0
                else:
                    out_conf[k+1] = 0.0
            elif dx > max(12.0, .35*dy):
                sib_b = [pts[j, 0] for j in range(start, start+6, 2) if j != k and conf[j] >= .40]
                sib_t = [pts[j+1, 0] for j in range(start, start+6, 2) if j != k and conf[j+1] >= .40]
                if sib_b and sib_t:
                    span_b = abs(pts[k, 0] - float(np.median(sib_b)))
                    span_t = abs(pts[k+1, 0] - float(np.median(sib_t)))
                    if span_b > span_t*1.5 + 8.:
                        out_conf[k] = 0.0
                    elif span_t > span_b*1.5 + 8.:
                        out_conf[k+1] = 0.0
                    else:
                        out_conf[k] = out_conf[k+1] = 0.0
                else:
                    out_conf[k] = out_conf[k+1] = 0.0
    if med_near_h is not None and med_near_base_y is not None:
        for k in (0, 2, 4):
            if conf[k] >= .40 and pts[k, 1] > med_near_base_y - .15*med_near_h:
                out_conf[k] = 0.0
    return pts, out_conf


def observe(frame, index, detections, use_paint=True, sanitize_stumps=False):
    """Use heatmap labels unless a measured return and transverse lines disambiguate ends."""
    h, w = frame.shape[:2]
    lines = partial_corners(frame) if use_paint else {}
    result = _paint_observations(lines, index, h)
    references = {}
    for key in (12, 13, 16, 17):
        if key in lines and key+2 in lines and key+2 in result:
            references[0 if key < 16 else 6] = lines[key+2]
    # Ignore isolated line detections which reverse the pitch direction.
    if len(references) == 2 and references[6].xy[1]-references[0].xy[1] < .13*h:
        references.clear()
    if sanitize_stumps:
        detections = [filter_impossible_stumps(pts, confidence, h, w) for pts, confidence in detections]
    for pts, confidence in detections:
        for j, (p, score) in enumerate(zip(pts, confidence)):
            if not score >= .40 or not (0 <= p[0] < w and 0 <= p[1] < h):
                continue
            key = j
            if len(references) == 2:
                matches = []
                for offset, line in references.items():
                    dx = abs(p[0]-line.xy[0])
                    # Wicket height from horizontal scale is only a loose association
                    # gate. The fit receives the original measured pixels.
                    height = dx * STUMP_HEIGHT/HALF_WIDTH
                    expected = line.xy[1] + line.slope*(p[0]-line.xy[0]) - (j%2)*height
                    if dx > .07*w and abs(expected-p[1]) < max(.009*h, (.28 if j%2 else .10)*height):
                        matches.append(offset+j%6)
                if len(matches) != 1:
                    continue
                key = matches[0]
            if key not in result or score > result[key].weight:
                source = "stump" if key == j else "stump_reassociated"
                result[key] = Observation(p, float(score), source, (index,))
    if 8 not in result:
        base = middle_base(frame, lines)
        if base is not None:
            result[8] = Observation(base, .65, "shaft_base", (index,))
    return result


def uncertainty(solution, obj, length, directions=()):
    """Local linearized 1-sigma sensitivity to pixel noise, including unknown log focal."""
    K = solution["K"]
    def jacobian(points):
        _, jac = cv2.projectPoints(points, solution["rvec"], solution["tvec"], K, None)
        return np.column_stack((jac[:, :6], (jac[:, 6]+jac[:, 7])*K[0, 0]))

    design = jacobian(obj)
    for pair, normal in directions:
        derivative = jacobian(pair)
        design = np.vstack((design, normal @ (derivative[2:]-derivative[:2])))
    if np.linalg.matrix_rank(design) < 7:
        return None
    noise = max(1., solution["rmse_px"])
    inverse = np.linalg.pinv(design) * noise
    delta = jacobian(icc_stump_world_points(length)) @ inverse
    return dict(focal_relative_sigma=float(np.linalg.norm(inverse[-1])),
                wicket_sigma_px=float(np.linalg.norm(delta.reshape(12, -1), axis=1).max()),
                pixel_noise_px=float(noise))


def solve_observations(shape, length, observed, locked_f=None):
    """Fit one camera to unique IDs. Duplicate frames and projections add no constraints."""
    world = world_points(length)
    keys = sorted(observed)
    if len(keys) < 4 or not BATTER.intersection(keys) or BATTER.issuperset(keys):
        return None
    obj = world[keys]
    pixels = np.array([observed[k].xy for k in keys], dtype=float)
    if (np.ptp(obj[:, 0]) < .09 or np.ptp(obj[:, 1]) < length-2*OFFSET-.01 or
            np.linalg.matrix_rank(obj-obj.mean(0)) < 2 or not np.isfinite(pixels).all()):
        return None
    # A set of intersections exclusively on a single return is underconstrained.
    if np.ptp(pixels[:, 0]) < 5 or np.ptp(pixels[:, 1]) < .13*shape[0]:
        return None
    weights = np.array([observed[k].weight for k in keys])
    directions = []
    for key in keys:
        slope = observed[key].return_slope
        if key >= 12 and slope is not None and (key ^ 2) not in observed:
            pair = world[[key, key ^ 2]]
            directions.append((pair, np.array([1., -slope])/np.hypot(1., slope)))
    if len(keys) == 4 and (len(directions) < 2 or min(keys) < 12):
        return None
    solution = _fit(obj, pixels, shape, length, locked_f, weights=weights, directions=directions)
    if solution is None:
        return None
    sigma = uncertainty(solution, obj, length, directions)
    scale = max(shape[:2])
    # A single point at the opposite end can leave the hidden wicket weakly
    # constrained. Retain diagnostic alignment but withhold trajectory use.
    if (sigma is None or sigma["focal_relative_sigma"] > .30 or
            sigma["wicket_sigma_px"] > max(12., .02*scale)):
        return None
    solution["alignment_only"] = (sigma["focal_relative_sigma"] > .15 or
                                  sigma["wicket_sigma_px"] > max(7., .009*scale))
    sources = {}
    for end, far in (("batter", True), ("bowler", False)):
        labels = {"stumps" if k < 12 else "creases" for k in keys if (k in BATTER) == far}
        sources[end] = "mixed" if len(labels) > 1 else labels.pop()
    solution.update(sources=sources, uncertainty=sigma, landmark_ids=keys,
                    observations={k: observed[k] for k in keys})
    return solution



def robust_solve(shape, length, evidence):
    """Allow one inconsistent ID when the remaining points independently constrain pose."""
    evidence = dict(evidence)
    for start, corner in ((0, 12), (6, 16)):
        # Discard a duplicated heatmap row or feet well away from a measured line.
        pair = next((k for k in (corner, corner+1) if k in evidence and k+2 in evidence), None)
        if pair is None:
            continue
        base = evidence[pair+2].xy
        for k in range(start, start+6):
            if k not in evidence:
                continue
            x, y = evidence[k].xy
            width = abs(x-base[0])
            expected = base[1] - (k%2)*width*STUMP_HEIGHT/HALF_WIDTH
            if abs(y-expected) > .25*width + .01*shape[0]:
                evidence.pop(k)
    solution = solve_observations(shape, length, evidence)
    if solution is not None or len(evidence) < 7:
        return solution
    proposals = []
    for skip in evidence:
        reduced = {k: v for k, v in evidence.items() if k != skip}
        fit = solve_observations(shape, length, reduced)
        if fit:
            proposals.append(fit)
    if not proposals:
        return None
    best = min(proposals, key=lambda s: s["rmse_px"])
    for other in proposals:
        if other["rmse_px"] > 1.5*best["rmse_px"]+.5:
            continue
        if np.max(np.linalg.norm(best["reproj_2d"]-other["reproj_2d"], axis=1)) > .008*max(shape[:2]):
            return None
    return best


def _cluster(samples, tolerance):
    """One vote per frame for each ID. Discard ties between incompatible positions."""
    pixels = np.array([s.xy for s in samples])
    distance = np.linalg.norm(pixels[:, None]-pixels, axis=2)
    counts = (distance <= tolerance).sum(axis=1)
    centre = counts.argmax()
    if counts[centre] <= len(samples)/2:
        return None
    keep = distance[centre] <= tolerance
    chosen = [s for s, ok in zip(samples, keep) if ok]
    best = max(chosen, key=lambda s: s.weight)
    slopes = [s.return_slope for s in chosen if s.return_slope is not None]
    return Observation(np.median(pixels[keep], axis=0), float(np.median([s.weight for s in chosen])),
                       best.source, tuple(s.frames[0] for s in chosen),
                       float(np.median(slopes)) if slopes else None)


def pool(observations, transforms, shape):
    """Align actual pixels in a verified motion window. Never pool projected points."""
    samples = {}
    for i, matrix in transforms.items():
        for key, item in observations[i].items():
            xy = matrix[:, :2] @ item.xy + matrix[:, 2]
            slope = item.return_slope
            if slope is not None:
                dx, dy = matrix[:, :2] @ [slope, 1.]
                slope = float(dx/dy) if abs(dy) > .1 else None
            samples.setdefault(key, []).append(Observation(xy, item.weight, item.source, (i,), slope))
    tolerance = max(3., .005*max(shape[:2]))
    result = {}
    for key, group in samples.items():
        item = _cluster(group, tolerance)
        if item is not None:
            result[key] = item
    return result


def _transforms(gray, motion, anchor, radius, scale):
    """Direct round-trip optical flow plus unbroken incremental camera motion."""
    from .pose_tracking import direct_match
    reference = gray(anchor)
    points = cv2.goodFeaturesToTrack(reference, 450, .006, 7)
    transforms = {anchor: np.eye(2, 3)}
    for direction in (-1, 1):
        cumulative = np.eye(3)
        for count in range(1, radius+1):
            i = anchor+direction*count
            if i < 0 or i >= len(motion):
                break
            step = motion[i if direction > 0 else i+1]
            if step is None or abs(np.linalg.norm(step[:, 0])-1.) > .015:
                break
            if direction < 0:
                step = cv2.invertAffineTransform(step)
            cumulative[:2] = step @ cumulative
            if abs(np.linalg.norm(cumulative[:2, 0])-1.) > .02:
                break
            guess = cumulative[:2].copy()
            guess[:, 2] *= scale
            fit = direct_match(reference, gray(i), points, guess)
            if fit is None:
                break
            fit[:, 2] /= scale
            transforms[i] = cv2.invertAffineTransform(fit)
    return transforms


def _consistent_group(poses, motion, shape, *, single_shot=False):
    """Retain the largest group agreeing in focal length and both wicket projections."""
    # Precompose camera motion once per continuous shot. Rewalking the
    # intervening frames for every pair of fits was cubic in clip length.
    transforms = {}
    segment = 0
    current = np.eye(3)
    for i, step in enumerate(motion):
        if step is None or abs(np.linalg.norm(step[:, 0])-1.) > .015:
            segment = i
            current = np.eye(3)
        else:
            current[:2] = step @ current
        if i in poses:
            transforms[i] = segment, current.copy()
    groups = []
    for i, first in poses.items():
        group = {}
        segment, matrix = transforms[i]
        reference_points = cv2.transform(first["reproj_2d"][:, None],
                                         cv2.invertAffineTransform(matrix[:2]))[:, 0]
        for j, other in poses.items():
            if abs(first["f"]/other["f"]-1) > .10:
                continue
            other_segment, target = transforms[j]
            if segment != other_segment:
                continue
            expected = reference_points @ target[:2, :2].T + target[:2, 2]
            delta = np.linalg.norm(expected-other["reproj_2d"], axis=1)
            if delta.max() <= max(6., .011*max(shape[:2])):
                group[j] = other
        groups.append(group)
    if not groups:
        return {}
    groups.sort(key=lambda g: (-len(g), sum(v["rmse_px"] for v in g.values())))
    primary = groups[0]
    if single_shot:
        # Four corners alone need repeated agreement in image space. Similar
        # camera coordinates cannot resolve competing fits or bridge cuts.
        if any(len(g)==len(primary) and g.keys().isdisjoint(primary) for g in groups[1:]):
            return {}
        return primary
    reference = next(iter(primary.values()))
    # Independent segments may confirm the same fixed camera, but no image
    # measurement or motion transform is carried through a break.
    selected = dict(primary)
    for group in groups[1:]:
        if not group or group.keys() & selected.keys():
            continue
        other = next(iter(group.values()))
        distance = np.linalg.norm(reference["cam_pos"]-other["cam_pos"])
        if (abs(reference["f"]/other["f"]-1) < .08 and
                distance < max(.45, .09*abs(reference["cam_pos"][1]))):
            selected.update(group)
        elif len(group) == len(primary):
            return {}
    return selected


def recover(frames, observations, motion, length, fps, *, single_shot=False):
    """Collect complementary details, retain direct fits, then lock one focal length."""
    shape = frames[0].shape
    scale = min(1., 640./max(shape[:2]))

    @lru_cache(maxsize=64)
    def gray(i):
        small = cv2.resize(frames[i], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    radius = max(4, round(.5*fps))
    poses = {}
    for start in range(0, len(frames), radius):
        block = range(start, min(len(frames), start+radius))
        anchor = max(block, key=lambda i: (len(observations[i]), -abs(i-start-radius//2)))
        if not observations[anchor]:
            continue
        transforms = _transforms(gray, motion, anchor, radius, scale)
        combined = pool(observations, transforms, shape)
        # Prefer repeated sightings in longer windows. Keep rare landmarks
        # available for complementary frames with short-lived visibility.
        repeated = {k: v for k, v in combined.items() if len(v.frames) >= max(2, len(transforms)//4)}
        fit = robust_solve(shape, length, repeated)
        if fit is None:
            fit = robust_solve(shape, length, combined)
        if fit:
            poses[anchor] = fit
        # Independent measurements also work on a textureless pitch.
        for i in block:
            if i in poses or len(observations[i]) < 4:
                continue
            direct = solve_observations(shape, length, observations[i])
            if direct:
                poses[i] = direct
    strong = {i: s for i, s in poses.items() if not s["alignment_only"]}
    group = _consistent_group(strong or poses, motion, shape, single_shot=single_shot)
    if not group:
        return {}
    focal = float(np.median([s["f"] for s in group.values()]))
    locked = {}
    for i, item in group.items():
        fit = solve_observations(shape, length, item["observations"], focal)
        if fit:
            locked[i] = dict(fit, frame=i)
    reliable = {i: s for i, s in locked.items() if not s["alignment_only"]}
    return reliable or locked



def recover_popping_creases(frames, motion, length, fps):
    """Last resort for a landscape broadcast with obscured bowling lines."""
    h,w = frames[0].shape[:2]
    if w <= h or len(frames) < 3:
        return {}
    observed = [_paint_observations(popping_corners(frame), i, h)
                for i,frame in enumerate(frames)]
    # Keep this evidence separate from potentially unrelated stump heatmaps.
    # Require complete intersections on multiple frames and the normal checks
    # for uncertainty, camera motion, pose consensus and locked focal length.
    if sum(bool(row) for row in observed) < 3:
        return {}
    poses = recover(frames, observed, motion, length, fps, single_shot=True)
    return poses if len(poses) >= 3 else {}


def quality_report(cal):
    """Record measured identities and the local uncertainty of each original fit."""
    length = cal["pitch_length_m"]
    world = world_points(length)
    metrics = []
    for i, pose in cal["keyframes"].items():
        if "observations" in pose:
            measured = pose["observations"]
        elif "landmarks_3d" in pose:
            measured = {}
            for p, xy in zip(pose["landmarks_3d"], pose["landmarks_2d"]):
                key = int(np.argmin(np.linalg.norm(world-p, axis=1)))
                measured[key] = Observation(xy, 1., "crease" if key >= 12 else "stump", (i,))
        else:
            measured = {j: Observation(pose["pts_2d"][j], float(score), "stump", (i,))
                        for j, score in enumerate(pose["confs"]) if score >= .25}
        pose["landmarks"] = [
            {"id": NAMES[key], "source": item.source, "frames": list(item.frames),
             "weight": item.weight, "xy": item.xy.tolist()}
            for key, item in measured.items()]
        if "uncertainty" not in pose:
            pose["uncertainty"] = uncertainty(pose, world[list(measured)], length)
        if pose["uncertainty"]:
            metrics.append(pose["uncertainty"])
    span = max(cal["W"], cal["H"])
    # Original stump/rectangle fits use the same sensitivity thresholds.
    if not metrics or all(s["focal_relative_sigma"] > .15 or
                          s["wicket_sigma_px"] > max(7., .009*span) for s in metrics):
        cal["alignment_only"] = True
    grade = "alignment_only" if cal.get("alignment_only") else (
        "recovered" if any("sources" in p for p in cal["keyframes"].values()) else "measured")
    return dict(grade=grade, coverage=float(np.mean(cal["valid_pose"])),
                max_wicket_sigma_px=max((s["wicket_sigma_px"] for s in metrics), default=None),
                max_focal_relative_sigma=max((s["focal_relative_sigma"] for s in metrics), default=None))

