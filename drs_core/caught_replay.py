"""Synchronized overview and keeper detail from the same source frame."""
from functools import lru_cache
from itertools import chain
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw, ImageOps

from .caught_behind import frames, region
from .portrait import label_font
from .replay_layout import replay_size, split_views
from .zoom_renderer import Magnifier, ease


FONT = lru_cache(maxsize=24)(label_font)
BG, TEXT, DIM, MINT = "#091726", "#F3F8FF", "#A5B9CC", "#52E2C0"
SHORT_EDGE = 720
FPS = 30


def label(draw, at, value, size=18, color=TEXT, bold=True, anchor="lm"):
    draw.text(at, value, fill=color, font=FONT(size, bold), anchor=anchor)


def crop(frame, center, span, size):
    w, h = size
    x, y, r, b = region(frame.shape, *center, span*w/h, span)
    patch = Image.fromarray(cv2.cvtColor(frame[y:b,x:r], cv2.COLOR_BGR2RGB))
    return ImageOps.fit(patch, size, method=Image.Resampling.BILINEAR)


def zoom_strength(i, zoom):
    if not zoom:
        return 0.
    start, full, release, end = zoom["window"]
    return float(ease(min((i-start)/max(1, full-start), (end-i)/max(1, end-release))))


def views(frame, i, report, lens=None, strength=0.):
    overview_size, keeper_size, _ = split_views(*replay_size(*frame.shape[1::-1], SHORT_EDGE))
    x,y,h,u,v,k = report["layout"]
    bodies = [row["body"] for row in report["observations"]
              if abs(row["frame"]-i) <= .12*report["fps"] and row["body"]]
    if bodies:
        u,v = np.mean(bodies, axis=0)
    top = v-1.3*k
    bottom = y+.34*h
    center = np.array([(x+u)/2, (top+bottom)/2])
    overview_frame = frame
    if lens is not None and strength > 0:
        target = np.array(report["bat_zoom"]["center_px"])
        # Keep the rim within the overview when a shot is wide of the stumps.
        margin = np.maximum(0, (bottom-top)*np.array([overview_size[0]/overview_size[1], 1])/2-lens.r-2)
        center += strength*(np.clip(center, target-margin, target+margin)-center)
        overview_frame = lens.draw(frame, target, strength)
    overview = crop(overview_frame, center, bottom-top, overview_size)
    # Include the same square around the keeper even in a narrow detail pane.
    span = 1.44*k*max(1,keeper_size[1]/keeper_size[0])
    keeper = crop(frame, (u, v-.52*k), span, keeper_size)
    return overview, keeper


def screen(overview, keeper, size):
    result = Image.new("RGB", size)
    result.paste(overview, (0, 0))
    result.paste(keeper, split_views(*size)[2])
    return result


def render(video, report, folder):
    lo, hi = report["window"]
    # Keep each output image tied to a real source exposure, including slow motion.
    zoom = report.get("bat_zoom")
    strengths = [zoom_strength(i, zoom) for i in range(lo, hi+1)]
    # Quarter speed for context, easing to one eighth through the close-up.
    durations = (1+np.asarray(strengths))*4*FPS/report["fps"]
    boundaries = np.rint(np.r_[0, durations.cumsum()]).astype(int)
    lens = None
    if zoom:
        w,h = report["width"],report["height"]
        lens = Magnifier(w, h, zoom["factor"], zoom["diameter_px"]/min(w,h))
    start = report["approach_frame"]
    stop = min(hi, start+round(.8*report["fps"]))
    selected = np.linspace(start, stop, 6).round().astype(int)
    sheet = Image.new("RGB", (1200, 1024), BG)
    draw = ImageDraw.Draw(sheet)
    label(draw, (22,40), "CricDRS   /   Keeper sequence", 27, MINT)
    label(draw, (1178,40), report["decision"], 22, "#FFC766", anchor="rm")
    source = iter(frames(video, lo, hi))
    first = next(source, None)
    if first is None:
        raise RuntimeError("No frames for caught-behind replay")
    size = replay_size(*first[1].shape[1::-1], SHORT_EDGE)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)/"caught_replay.mp4"
        command = [get_ffmpeg_exe(), "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "pipe:0", "-an",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            count = 0
            for i, frame in chain([first],source):
                wide, keeper = views(frame, i, report, lens, strengths[count])
                for n in np.flatnonzero(selected == i):
                    x, y = 16+392*int(n%3), 82+460*int(n//3)
                    sheet.paste(ImageOps.fit(keeper,(384,384),Image.Resampling.LANCZOS), (x,y))
                    label(draw, (x+6,y+411), f"Frame {i}", 20)
                    label(draw, (x+378,y+411), f"{i/report['fps']:.3f} s", 19, DIM, anchor="rm")
                data = screen(wide, keeper, size).tobytes()
                for _ in range(boundaries[count+1]-boundaries[count]):
                    process.stdin.write(data)
                count += 1
        if process.returncode or count != hi-lo+1:
            raise RuntimeError("Incomplete caught-behind replay")
        path.replace(folder/path.name)
    sheet.save(folder/"keeper_sequence.png")
