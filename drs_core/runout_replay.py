"""Synchronized, source-only run-out replay. Never interpolate between exposures."""
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import cv2
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw

from .portrait import FPS, label_font


INK = "#091526"
SLATE = "#13263C"
MUTED = "#ABC2D5"
WHITE = "#F7FBFF"
MINT = "#4DEBD0"
AMBER = "#FFCA59"
DURATION = 13
font = lru_cache(maxsize=32)(label_font)


def sequence(review):
    """Three seconds slow motion, four stepping, four split, two on the card."""
    slow = review["slow_frames"]
    steps = review["step_frames"]
    key = review["frame"]
    pivot = steps.index(key)
    for n in range(3*FPS):
        # Use source times here so a repeated video frame cannot speed up the throw.
        target = slow[0] + (slow[-1]-slow[0])*n/(3*FPS-1)
        yield "slow", min(slow, key=lambda i: abs(i-target))
    for phase, offsets in (
        ("step", [-4,-3,-2,-1,0,0,1,2,3,4,3,2,1,0]),
        ("split", [-2,-1,-1,0,0,1,2,2,1,0,0,0]),
    ):
        for n in range(4*FPS):
            offset = offsets[n*len(offsets)//(4*FPS)]
            yield phase, steps[max(0, min(len(steps)-1, pivot+offset))]
    for _ in range(2*FPS):
        yield "card", key


def crop(frame, centre, view_height, size):
    """Move a fixed-aspect window inside the image without stretching it."""
    h, w = frame.shape[:2]
    ratio = size[0]/size[1]
    ch = max(1, min(round(view_height), h, int(w/ratio)))
    cw = max(1, min(w, round(ch*ratio)))
    left = max(0, min(w-cw, round(centre[0]-cw/2)))
    top = max(0, min(h-ch, round(centre[1]-ch/2)))
    patch = frame[top:top+ch, left:left+cw]
    rgb = cv2.cvtColor(cv2.resize(patch, size, interpolation=cv2.INTER_AREA if ch > size[1]
                                 else cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def overview(frame, size):
    h, w = frame.shape[:2]
    scale = min(size[0]/w, size[1]/h)
    small = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))))
    view = Image.new("RGB", size, INK)
    view.paste(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)),
               ((size[0]-small.shape[1])//2, (size[1]-small.shape[0])//2))
    return view


def draw(frame, review, phase, index, fps):
    image = Image.new("RGB", (1280,720), INK)
    pen = ImageDraw.Draw(image)

    def text(x, y, title, size, color=WHITE, anchor="lm", bold=True):
        pen.text((x,y), title, font=font(size,bold), fill=color, anchor=anchor)

    key = review["frame"]
    box, crease = review["wicket_box"], review["crease_point"]
    split = phase in ("split","card") and box is not None and crease is not None
    if split:
        x, y, w, h = box
        # Both panels come from the very same frame. Keep the crops fixed for comparison.
        image.paste(crop(frame, (x+w/2, y+.39*h), h*1.60, (396,508)), (0,106))
        side = 1 if crease[0] > x+w/2 else -1
        focus = (crease[0]+side*.17*h, crease[1]-.18*h)
        image.paste(crop(frame, focus, h*1.18, (880,508)), (400,106))
        pen.rectangle((0,66,1279,105), fill=SLATE)
        text(26,86,"01    WICKET",18,MINT)
        text(424,86,"02    BAT & CREASE",18,MINT)
        text(1254,86,"SAME FRAME",16,MUTED,"rm")
    elif phase != "slow" and box is not None and crease is not None:
        x, y, w, h = box
        span = abs(crease[0]-x-w/2)
        centre = ((x+w/2+crease[0])/2, (y+crease[1])/2)
        image.paste(crop(frame, centre, max(h*2.14, (span+2.4*h)*548/1280), (1280,548)), (0,66))
    elif phase == "slow" and box and crease and 1.7 < frame.shape[1]/frame.shape[0] < 1.85:
        # Fill the broadcast window on landscape footage, keeping the wicket in view.
        h, w = frame.shape[:2]
        view_h = w*548/1280
        cy = max(.47*h, box[1]+box[3]+.08*h-view_h/2)
        image.paste(crop(frame, (w/2, cy), view_h, (1280,548)), (0,66))
    else:
        image.paste(overview(frame,(1280,548)), (0,66))

    for x in (30,44,58):
        pen.polygon([(x,46),(x+10,20),(x+19,20),(x+9,46)],fill=MINT)
    text(89,34,"CricDRS",30)
    pen.line((233,18,233,48),fill="#3C5067",width=2)
    text(256,34,"RUN OUT REVIEW",23)
    stage = {"slow":"SLOW MOTION","step":"FRAME BY FRAME","split":"SYNCHRONIZED VIEW",
             "card":"DECISION"}[phase]
    if phase == "split" and not split:
        stage = "FRAME REVIEW"
    text(788,34,stage,18,MINT,"rm")
    text(842,34,f"FRAME  {index:03d}",21)
    text(1250,34,f"{index/fps:.3f} s",22,MUTED,"rm")
    pen.rectangle((0,614,1279,616),fill=MINT)

    manual = review["cue"] == "manual"
    label = "Reviewed break" if manual else "First LED flash"
    if phase == "card":
        decision = review["decision"]
        color = {"OUT":"#FF6175", "NOT OUT":MINT, None:AMBER}[decision]
        pen.rectangle((0,614,1279,617), fill=color)
        text(30,668,decision or "INCONCLUSIVE",39,color)
        text(1250,652,"REVIEWER'S DECISION" if decision else "MANUAL REVIEW REQUIRED",18,WHITE,"rm")
        text(1250,686,f"{label}   /   Frame {key}" if decision else
             "Check the wicket break and grounding behind the crease.",21,MUTED,"rm",False)
    elif phase == "slow":
        text(30,666,"Approach",30)
        text(1250,666,"WATCH THE THROW AND THE BAT",18,MUTED,"rm")
        progress = (index-review["slow_frames"][0])/max(1,review["slow_frames"][-1]-review["slow_frames"][0])
        pen.rectangle((0,714,round(progress*1279),719),fill=MINT)
    else:
        cue = label if index == key else ("Before " if index < key else "After ")+label[0].lower()+label[1:]
        text(30,666,cue,28,AMBER if index == key else WHITE)
        frames = review["step_frames"]
        for j, source in enumerate(frames):
            x = 1246-(len(frames)-1-j)*85
            fill = (AMBER if source == key else MINT) if index == source else SLATE
            pen.rounded_rectangle((x-71,643,x,689),radius=5,fill=fill)
            text(x-35,667,str(source),19,INK if index == source else AMBER if source == key else MUTED,"mm")
    return image


def render(frames, review, info, directory, prefix, height):
    width = height*16//9
    destination = directory / f"{prefix}_runout_replay.mp4"
    still = directory / f"{prefix}_runout_freeze.png"
    fps = info["nominal_fps"]
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp)/"replay.mp4"
        png = Path(tmp)/"freeze.png"
        cmd = [get_ffmpeg_exe(), "-loglevel", "error", "-f","rawvideo", "-pix_fmt","rgb24",
               "-s",f"{width}x{height}", "-r",str(FPS), "-i","pipe:0", "-an", "-c:v","libx264",
               "-preset","veryfast","-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
        previous = None
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for phase, i in sequence(review):
                if previous != (phase, i):
                    image = draw(frames[i], review, phase, i, fps)
                    if image.size != (width, height):
                        image = image.resize((width, height), Image.Resampling.LANCZOS)
                    if phase == "split" and i == review["frame"] and not png.exists():
                        image.save(png)
                    buf = image.tobytes()
                    previous = (phase, i)
                proc.stdin.write(buf)
        if proc.returncode:
            raise RuntimeError(f"Run-out encoding failed ({proc.returncode})")
        path.replace(destination)
        png.replace(still)
    return dict(video=str(destination), freeze=str(still), width=width, height=height,
                fps=FPS, duration_s=DURATION, synchronized_crops=bool(review["wicket_box"] and review["crease_point"]))
