"""Slow source-frame reviews. Separate files and labels from the verdict renderer."""
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from .camera_recovery import transport

TEAL = (205, 229, 68)
GOLD = (36, 188, 255)
WHITE = (246, 246, 246)
BLUE = (254, 175, 90)
GRAY = (180, 174, 163)
INK = (29, 22, 14)


def label(image, text, xy, width, color=WHITE, size=.65):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(size, width / max(1, cv2.getTextSize(text, font, 1., 1)[0][0]))
    cv2.putText(image, text, xy, font, scale, color, 1, cv2.LINE_AA)


def pixel(point, scale):
    return round(point["u"]*scale), round(point["v"]*scale)


def trail(image, i, points, motion, scale):
    previous = None
    for p in points:
        f = p["frame"]
        if f > i:
            break
        xy = transport([[p["u"], p["v"]]], motion, f, i)
        if xy is None:
            previous = None
            continue
        center = tuple(np.rint(xy[0]*scale).astype(int))
        forecast = p["source"] == "prediction"
        color = GOLD if forecast else (BLUE if p["source"] == "arc_motion" else TEAL)
        if previous is not None and not forecast:
            cv2.line(image, previous, center, INK, 5, cv2.LINE_AA)
            cv2.line(image, previous, center, color, 2, cv2.LINE_AA)
        cv2.circle(image, center, 4, INK, -1, cv2.LINE_AA)
        cv2.circle(image, center, 3, color, -1, cv2.LINE_AA)
        if f == i:
            cv2.circle(image, center, 12, color, 2, cv2.LINE_AA)
        previous = center


def draw_calibration(image, cal, i, scale):
    """Draw only supported projections. Never display the placeholder poses."""
    from .creases import world_corners
    from .metrology import icc_stump_world_points
    if not cal["valid_pose"][i]:
        return "Camera unavailable"
    length = cal["pitch_length_m"]
    def pixels(world):
        xy = cv2.projectPoints(world,cal["rvecs"][i],cal["tvecs"][i],
                               cal["K"],cal["dist"])[0][:,0]
        return np.rint(xy*scale).astype(np.int32)
    overlay = image.copy()
    for far in (True,False):
        corners = pixels(world_corners(length,far))
        cv2.polylines(overlay,[corners[[0,1,3,2]]],True,TEAL,1,cv2.LINE_AA)
        for x,y in corners:
            cv2.circle(overlay,(x,y),4,TEAL,2,cv2.LINE_AA)
    stumps = pixels(icc_stump_world_points(length))
    for a,b in zip(stumps[::2],stumps[1::2]):
        cv2.line(overlay,a,b,GOLD,2,cv2.LINE_AA)
    cv2.addWeighted(overlay,.82,image,.18,0.,image)
    if "reference_offset" in cal:
        return f"Verified source frame {i+cal['reference_offset']}"
    if i in cal["keyframes"]:
        return "Measured"
    if i in cal["tracked_from"]:
        return f"Tracked from frame {cal['tracked_from'][i]}"
    return "Interpolated"


def draw_overlay(image, i, points, candidates, scale):
    """Connect only consecutive observations. Unverified candidates stay separate."""
    previous = None
    for frame, point in points.items():
        if frame > i:
            break
        center = pixel(point, scale)
        if previous and frame == previous[0] + 1:
            cv2.line(image, previous[1], center, INK, 6, cv2.LINE_AA)
            cv2.line(image, previous[1], center, TEAL, 3, cv2.LINE_AA)
        cv2.circle(image, center, 3, TEAL, -1, cv2.LINE_AA)
        previous = frame, center
    if i in points:
        cv2.circle(image, pixel(points[i], scale), 13, TEAL, 2, cv2.LINE_AA)
    else:
        for p in candidates.get(i, []):
            cv2.circle(image, pixel(p, scale), 9, GOLD, 2, cv2.LINE_AA)


def draw_trajectory(image, i, points, scale, turn):
    """Draw the display fit progressively. Leave unsupported intervals blank."""
    previous = None
    for frame, p in points.items():
        if frame > i:
            break
        xy = pixel(p, scale)
        if previous and previous[0] + 1 == frame:
            _, start, inferred = previous
            if inferred or p["interpolated"]:
                end = tuple(round((a+b)/2) for a,b in zip(start, xy))
                color = GOLD
            else:
                end, color = xy, TEAL
            cv2.line(image, start, end, INK, 7, cv2.LINE_AA)
            cv2.line(image, start, end, color, 4, cv2.LINE_AA)
        if frame == turn:
            cv2.circle(image, xy, 8, WHITE, 2, cv2.LINE_AA)
        if frame == i:
            color = GOLD if p["interpolated"] else TEAL
            cv2.circle(image, xy, 12, color, 2, cv2.LINE_AA)
        previous = frame, xy, p["interpolated"]


def fitted_overlay(fit, cal, timing=None, recovered=()):
    """Display accepted pixels. A bracketed projection is display-only."""
    from .physics_drs import MAX_OBSERVATION_GAP, project_per_frame
    from .flight_recovery import continuous

    points = {}
    for p in [*recovered, *fit["inliers"]]:
        i = int(p["frame"])
        if (i <= fit.get("impact_frame", i) and 0 <= p.get("err_px", 0) <= 7
                and (timing is None or (cal["valid_pose"][i] and not timing["is_dup"][i]))):
            points[i] = dict(frame=i, u=float(p["u"]), v=float(p["v"]), interpolated=False)
    marker = None
    if points and timing is not None:
        t = timing["t_true"]
        turn = fit["t_bounce_abs"]
        valid = [i for i in range(min(points), max(points)+1)
                 if not timing["is_dup"][i] and cal["valid_pose"][i]]
        nearest = min(valid, key=lambda i: abs(t[i]-turn), default=None)
        before = max((i for i in points if t[i] <= turn), default=None)
        after = min((i for i in points if t[i] >= turn), default=None)
        if (nearest is not None and before is not None and after is not None
                and t[after]-t[before] <= MAX_OBSERVATION_GAP + 1e-6 and continuous(cal, before, after)):
            marker = nearest
            if marker not in points:
                u, v = project_per_frame(np.array([fit["r_bounce"]], float), [marker], cal)[0]
                if 0 <= u < cal["W"] and 0 <= v < cal["H"]:
                    points[marker] = dict(frame=marker, u=float(u), v=float(v), interpolated=True)
                else:
                    marker = None
    return dict(status="rebound" if marker is not None else "incoming", bounce_frame=marker,
                points=[points[i] for i in sorted(points)], source="validated_flight")


def render_review(frames, fps, cal, report, result, path, fit=None, estimate=False, calibration=False,
                  overlay=None):
    """Show measured pixels and search areas. Never feed this video back to tracking."""
    searches = report.get("first_search", {}).get("search", []) + report.get("search", [])
    rows = {r["frame"]: r for r in searches + report.get("turn_search", [])}
    accepted = {p["frame"]:p for p in fit["inliers"]} if fit else {}
    points = report.get("estimate", {}).get("points", [])
    indices = [p["frame"] for p in points] if estimate else list(rows) + list(accepted)
    first = max(0, min(indices)-round(.22*fps)) if indices else 0
    last = min(len(frames)-1, max(indices)+round(.12*fps)) if indices else len(frames)-1
    if estimate:
        last = min(len(frames)-1,points[-1]["frame"]+round(.12*fps))
    h,w = frames[0].shape[:2]
    scale = min(720/w, 1000/h)
    W,H = 2*round(w*scale/2), 2*round(h*scale/2)
    # Include the diagnostic captions in a canvas with the source aspect ratio.
    canvas_w = 2*round((H+112)*w/(2*h))
    x = (canvas_w-W)//2
    path = Path(path)
    title = "ESTIMATED PATH   /   NO VERDICT" if estimate else f"TRACKING REVIEW   /   {result}"
    caption = "Teal  detector trail     Gold dots  prediction" if estimate else (
        "Blue  search     White  original     Gold  retry     Teal  fit" if rows else
        ("Teal  accepted observations   /   No crop retry" if fit else
         report.get("failure", "No reliable track").split(" | ")[0]))
    if estimate and "detector_gap" in report["estimate"]:
        caption = "Teal  detector     Blue  measured motion     No contact call"
    if calibration:
        first, last = 0, len(frames)-1
        title = "CAMERA ALIGNMENT   /   NO VERDICT"
        caption = "Projected positions     Teal  creases     Gold  wickets"
    if overlay is not None:
        observed = fit["inliers"] if fit else report.get("incoming_pixels", [])
        visual = report.get("visual", {})
        if visual:
            observed = visual["points"]
        tracked = dict(sorted((int(p["frame"]), p) for p in observed))
        first, last = 0, len(frames)-1
        title = "2D BALL OVERLAY   /   " + ("FITTED OBSERVATIONS" if fit else "NO VERDICT")
        caption = "Teal  fitted pixels     Gold  unverified candidates"
        if visual:
            title = "2D ONLY   /   " + visual["status"].upper()
            caption = "Teal  visual track     Gold  candidates     White  possible bounce"
        if not tracked:
            caption = "Gold  unverified candidates" if overlay else "No ball candidates detected"
        trajectory = ((report.get("overlay_trajectory") or fitted_overlay(fit, cal))
                      if fit else report.get("trajectory_2d"))
        replay_est = {} if fit else report.get("replay_estimate") or {}
        replay_added = replay_est.get("estimated") or []
        has_replay_path = False
        if trajectory:
            tracked = {int(p["frame"]): p for p in trajectory["points"]}
            title = "2D TRAJECTORY   /   " + {
                "rebound": "POSSIBLE BOUNCE",
                "incoming": "INCOMING ONLY",
                "insufficient": "INSUFFICIENT EVIDENCE",
            }[trajectory["status"]]
            caption = "Teal  fitted path     Gold  interpolated     White  possible bounce"
            if fit:
                title = "2D BALL OVERLAY   /   VALIDATED FLIGHT"
                caption = "Teal  observations     Gold  projected     White  fitted bounce"
            if replay_added:
                for p in replay_added:
                    f_idx = int(p["frame"])
                    if f_idx not in tracked:
                        tracked[f_idx] = dict(frame=f_idx, u=float(p["u"]), v=float(p["v"]), interpolated=True)
                        has_replay_path = True
                if has_replay_path:
                    tracked = dict(sorted(tracked.items()))
                    caption = "Teal  fitted path     Gold  estimated / interpolated     White  possible bounce"
        elif visual and replay_added:
            tracked = {int(p["frame"]): dict(p, interpolated=False) for p in visual["points"]}
            for p in replay_added:
                f_idx = int(p["frame"])
                if f_idx not in tracked:
                    tracked[f_idx] = dict(frame=f_idx, u=float(p["u"]), v=float(p["v"]), interpolated=True)
                    has_replay_path = True
            if has_replay_path:
                tracked = dict(sorted(tracked.items()))
                title = "2D REPLAY   /   " + replay_est.get("mode", "estimate").replace("_", " ").upper()
                caption = "Teal  visual track     Gold  dashed estimate     White  possible bounce"
        overlay_turn = trajectory["bounce_frame"] if trajectory else (
            replay_est.get("bounce_frame") if has_replay_path else visual.get("bounce_frame"))
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder)/"review.mp4"
        command = [get_ffmpeg_exe(), "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{canvas_w}x{H+112}", "-r", "30", "-i", "pipe:0", "-an", "-c:v", "libx264",
                   "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
        rate = min(15., fps/3)
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            for i in range(first,last+1):
                image = cv2.resize(frames[i], (W,H), interpolation=cv2.INTER_AREA)
                row = rows.get(i)
                if overlay is not None:
                    if trajectory or has_replay_path:
                        draw_trajectory(image, i, tracked, scale, overlay_turn)
                    else:
                        draw_overlay(image, i, tracked, overlay, scale)
                        turn = visual.get("bounce_frame")
                        if turn in tracked and i >= turn:
                            cv2.circle(image, pixel(tracked[turn], scale), 8, WHITE, 2, cv2.LINE_AA)
                elif calibration:
                    source = draw_calibration(image,cal,i,scale)
                elif estimate:
                    trail(image, i, points, cal["frame_motion"], scale)
                else:
                    if row:
                        a,b,c,d = [round(z*scale) for z in row["rect"]]
                        cv2.rectangle(image,(a,b),(c,d),BLUE,2)
                        for p in row["candidates"]:
                            color = GOLD if p["source"].startswith("recovery_") else WHITE
                            cv2.circle(image,pixel(p,scale),6,color,1,cv2.LINE_AA)
                    if i in accepted:
                        cv2.circle(image,pixel(accepted[i],scale),10,TEAL,2,cv2.LINE_AA)
                canvas = np.full((H+112,canvas_w,3),INK,np.uint8)
                canvas[52:52+H,x:x+W] = image
                label(canvas,title,(16,33),canvas_w-32,GOLD if estimate else TEAL,.78)
                label(canvas,caption,(16,H+76),canvas_w-32,WHITE,.58)
                detail = f"Frame {i}   /   {fps:.2f} fps source"
                if overlay is not None:
                    if trajectory or has_replay_path:
                        mode_tag = f"   /   {replay_est['mode']}" if has_replay_path and replay_est.get("mode") else ""
                        detail += f"{mode_tag}   /   Image space only   /   No verdict"
                    elif visual:
                        detail += f"   /   {visual['incoming']} incoming   /   {visual['outgoing']} rebound   /   No verdict"
                    else:
                        detail += f"   /   {len(tracked)} fitted frames   /   {len(overlay)} candidate frames"
                elif calibration:
                    detail += "   /   " + source
                elif cal is None or not cal["valid_pose"][i]:
                    detail += "   /   Camera unavailable"
                elif row and not estimate:
                    detail += "   /   " + " ".join(f"{s}x" for s in row["scales"])
                elif estimate:
                    detail += "   /   Contact unverified"
                label(canvas,detail,(16,H+99),canvas_w-32,GRAY,.51)
                repeats = round((i-first+1)*30/rate)-round((i-first)*30/rate)
                if i == last:
                    repeats += 20
                proc.stdin.write(canvas.tobytes()*repeats)
        if proc.returncode:
            raise RuntimeError("Recovery video encoding failed")
        tmp.replace(path)
