"""Synchronized overview and keeper detail from the same source frame."""
from functools import lru_cache
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw, ImageOps

from .caught_behind import frames, region
from .portrait import label_font


FONT = lru_cache(maxsize=24)(label_font)
BG, TEXT, DIM, MINT = "#091726", "#F3F8FF", "#A5B9CC", "#52E2C0"
HEIGHT = 720
OVERVIEW_WIDTH = 576
SIZE = (OVERVIEW_WIDTH + HEIGHT, HEIGHT)
FPS = 30


def label(draw, at, value, size=18, color=TEXT, bold=True, anchor="lm"):
    draw.text(at, value, fill=color, font=FONT(size, bold), anchor=anchor)


def crop(frame, center, span, size):
    w, h = size
    x, y, r, b = region(frame.shape, *center, span*w/h, span)
    patch = Image.fromarray(cv2.cvtColor(frame[y:b,x:r], cv2.COLOR_BGR2RGB))
    return ImageOps.fit(patch, size, method=Image.Resampling.BILINEAR)


def views(frame, i, report):
    x,y,h,u,v,k = report["layout"]
    bodies = [row["body"] for row in report["observations"]
              if abs(row["frame"]-i) <= .12*report["fps"] and row["body"]]
    if bodies:
        u,v = np.mean(bodies, axis=0)
    top = v-1.3*k
    bottom = y+.34*h
    overview = crop(frame, ((x+u)/2, (top+bottom)/2), bottom-top, (OVERVIEW_WIDTH, HEIGHT))
    keeper = crop(frame, (u, v-.52*k), 1.44*k, (HEIGHT, HEIGHT))
    return overview, keeper


def screen(overview, keeper):
    result = Image.new("RGB", SIZE)
    result.paste(overview, (0, 0))
    result.paste(keeper, (OVERVIEW_WIDTH, 0))
    return result


def render(video, report, folder):
    lo, hi = report["window"]
    # Keep each output image tied to a real source exposure, including slow motion.
    boundaries = np.rint(np.arange(hi-lo+2)*FPS*4/report["fps"]).astype(int)
    start = report["approach_frame"]
    stop = min(hi, start+round(.8*report["fps"]))
    selected = np.linspace(start, stop, 6).round().astype(int)
    sheet = Image.new("RGB", (1200, 1024), BG)
    draw = ImageDraw.Draw(sheet)
    label(draw, (22,40), "CricDRS   /   Keeper sequence", 27, MINT)
    label(draw, (1178,40), report["decision"], 22, "#FFC766", anchor="rm")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)/"caught_replay.mp4"
        command = [get_ffmpeg_exe(), "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "pipe:0", "-an",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            count = 0
            for i, frame in frames(video, lo, hi):
                wide, keeper = views(frame, i, report)
                for n in np.flatnonzero(selected == i):
                    x, y = 16+392*int(n%3), 82+460*int(n//3)
                    sheet.paste(keeper.resize((384,384), Image.Resampling.LANCZOS), (x,y))
                    label(draw, (x+6,y+411), f"Frame {i}", 20)
                    label(draw, (x+378,y+411), f"{i/report['fps']:.3f} s", 19, DIM, anchor="rm")
                data = screen(wide, keeper).tobytes()
                for _ in range(boundaries[count+1]-boundaries[count]):
                    process.stdin.write(data)
                count += 1
        if process.returncode or count != hi-lo+1:
            raise RuntimeError("Incomplete caught-behind replay")
        path.replace(folder/path.name)
    sheet.save(folder/"keeper_sequence.png")
