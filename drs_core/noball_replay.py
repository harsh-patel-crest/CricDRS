"""Source pictures, a synchronized detail view and a labelled freeze."""
from pathlib import Path
import subprocess
import tempfile

import cv2 as cv
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw

from .portrait import FPS, label_font
from .replay_layout import replay_size, split_views


def timeline(indices, key, stride_window=None):
    pos = indices.index(key)
    approach = indices[max(0,pos-18):pos+1]
    detail = indices[max(0,pos-3):pos+2]
    if stride_window is not None:
        lo,hi = stride_window
        detail = indices[max(0,indices.index(lo)-1):indices.index(hi)+2]
    for title, duration, sequence in (("APPROACH", 2, approach), ("STEP THROUGH", 2, detail),
                                      ("LANDING", 3, [key])):
        for n in range(duration*FPS):
            yield title, sequence[n*len(sequence)//(duration*FPS)]


def picture_bounds(frames):
    """Trim persistent black borders once so the source view stays steady."""
    h,w = frames[0].shape[:2]
    active = np.zeros((h,w), dtype=bool)
    for frame in frames:
        active |= cv.cvtColor(frame, cv.COLOR_BGR2GRAY) > 24
    ys = np.flatnonzero(active.mean(axis=1) > .02)
    xs = np.flatnonzero(active.mean(axis=0) > .02)
    if len(xs) < .5*w or len(ys) < .5*h:
        return 0,0,w,h
    return int(xs[0]),int(ys[0]),int(xs[-1]+1),int(ys[-1]+1)


def panel(frame, review, phase, index, height, bounds=None):
    """Fill both panes, with no header, footer, gutters or stretched footage."""
    scale = height/720
    width,height = replay_size(*frame.shape[1::-1],height)
    (context_w,context_h),(w,h),(dx,dy) = split_views(width,height)
    ax,ay = review["ankle"]
    r = review["torso_px"]
    x1,y1,x2,y2 = bounds or picture_bounds([frame])
    # Frame the delivery stride around the landing, leaving room for the trailing leg.
    sw = min(x2-x1, round((y2-y1)*context_w/context_h))
    sh = min(y2-y1, round(sw*context_h/context_w))
    sx = int(np.clip(ax-sw*(.5+.06*review["direction"]),x1,x2-sw))
    sy = int(np.clip(ay-sh*.7,y1,y2-sh))

    def resize(crop, target):
        method = cv.INTER_AREA if crop.shape[1] > target[0] else cv.INTER_CUBIC
        return cv.resize(crop,target,interpolation=method)

    context = resize(frame[sy:sy+sh,sx:sx+sw],(context_w,context_h))
    cw = max(1,min(x2-x1,round((y2-y1)*w/h),max(32,round(2.5*r))))
    ch = max(1,min(y2-y1,round(cw*h/w)))
    x0 = int(np.clip(ax-cw/2,x1,x2-cw))
    y0 = int(np.clip(ay+.07*r-ch/2,y1,y2-ch))
    detail = resize(frame[y0:y0+ch,x0:x0+cw],(w,h))
    panes = np.concatenate((context,detail),axis=0 if dy else 1)
    canvas = Image.fromarray(cv.cvtColor(panes,cv.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas,"RGBA")
    inset = round(16*scale)
    draw.text((inset,inset),f"FRAME  {index:03}",font=label_font(round(18*scale),True),
              anchor="lt",fill="white",stroke_width=max(1,round(2*scale)),stroke_fill="#111111")
    if review.get("stride_only"):
        draw.text((inset,context_h-inset),"CONTACT UNCONFIRMED",font=label_font(round(16*scale),True),
                  anchor="lb",fill="#ffcb70",stroke_width=max(1,round(2*scale)),stroke_fill="#111111")
    rear = review["camera"] == "behind_bowler"
    obs = next((o for o in review["observations"] if o["frame"] == index),None)
    line = review.get("projected_crease",{}).get(str(index))
    if obs and (rear or phase=="LANDING"):
        line = obs["line"]
    if line:
        off = line["centre"]-review["direction"]*line["width"]/2

        def point(t):
            z = off + line["slope"]*(t-line["base"])
            x,y = (t,z) if rear else (z,t)
            return round((x-x0)*w/cw),round((y-y0)*h/ch)

        a,b = (x0,x0+cw) if rear else (y0,y0+ch)
        ok,p,q = cv.clipLine((0,0,w,h),point(a),point(b))
        if ok:
            ends = [(dx+x,dy+y) for x,y in (p,q)]
            draw.line(ends,fill="#111111",width=max(2,round(5*scale)))
            draw.line(ends,fill="#46e7de",width=max(1,round(2*scale)))
            if rear:
                label = {"paint_confirmed":"PAINT CONFIRMED","paint_tracked":"TRACKED PAINT"}.get(
                    line.get("source"),"PROJECTED CREASE")
                draw.text((dx+inset,dy+inset),label,font=label_font(round(17*scale),True),
                          anchor="lt",fill="#46e7de",stroke_width=max(1,round(2*scale)),stroke_fill="#111111")
        if rear and obs:
            # Mark the sampled shoe edge without covering the gap to the line.
            x,y = obs["shoe_point"]
            u,v = dx+round((x-x0)*w/cw),dy+round((y-y0)*h/ch)
            r = max(3,round(7*scale))
            if dx+r < u < width-r and dy+r < v < height-r:
                box = (u-r,v-r,u+r,v+r)
                draw.ellipse(box,outline="#111111",width=max(2,round(4*scale)))
                draw.ellipse(box,outline="#ffffff",width=max(1,round(2*scale)))
    if phase != "LANDING":
        return cv.cvtColor(np.asarray(canvas),cv.COLOR_RGB2BGR)

    decision = review["decision"]
    accent = {"NO BALL":"#ff776b","FAIR FRONT FOOT":"#59e5ac"}.get(decision,"#ffcb70")
    call = decision or "INCONCLUSIVE"
    font = label_font(round(26*scale),True)
    caption = "FRONT FOOT  /  ESTIMATE" if decision else "FRONT FOOT"
    if review.get("stride_only"):
        caption = "DELIVERY STRIDE"
    if decision and "margin_range_cm" in review:
        lo,hi = sorted(map(abs,review["margin_range_cm"]))
        side = "BEHIND" if decision=="FAIR FRONT FOOT" else "OVER"
        if hi-lo <= 30:
            caption = f"EST. {int(np.floor(lo))}–{int(np.ceil(hi))} CM {side}"
        elif lo>=1:
            caption = f"EST. AT LEAST {int(np.floor(lo))} CM {side}"
    small = label_font(round(13*scale),True)
    length = max(draw.textlength(call,font=font),draw.textlength(caption,font=small))
    x,y = width-inset-round(length)-2*inset,height-inset-round(74*scale)
    draw.rounded_rectangle((x,y,width-inset,height-inset),round(7*scale),fill=(0,0,0,196))
    draw.text((x+inset,y+round(19*scale)),caption,font=small,fill="white",anchor="lm")
    draw.text((x+inset,y+round(48*scale)),call,font=font,fill=accent,anchor="lm")
    return cv.cvtColor(np.asarray(canvas),cv.COLOR_RGB2BGR)


def render(frames, indices, review, directory, prefix, height):
    window = None
    if review["frame"] is None:
        # The preview may be centred on an ankle. Keep the caller's landing
        # frame and decision null until there is independent contact evidence.
        stride = review["stride"]
        window = stride["window"]
        review = dict(review,frame=stride["candidate_frame"],ankle=stride["ankle"],
                      torso_px=stride["torso_px"],direction=-1,observations=[],stride_only=True)
    width,output_height = replay_size(*frames[indices[0]].shape[1::-1],height)
    bounds = picture_bounds([frames[i] for i in (indices[0], review["frame"], indices[-1])])
    destination = directory/f"{prefix}_noball_replay.mp4"
    still = directory/f"{prefix}_noball_freeze.png"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp)/"replay.mp4"
        cmd = [get_ffmpeg_exe(), "-loglevel","error","-f","rawvideo","-pix_fmt","bgr24",
               "-s",f"{width}x{output_height}","-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264",
               "-preset","veryfast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
        previous = None
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for phase,i in timeline(indices,review["frame"],window):
                if previous != (phase,i):
                    image = panel(frames[i],review,phase,i,height,bounds)
                    buf = image.tobytes()
                    previous = phase,i
                proc.stdin.write(buf)
        if proc.returncode or not cv.imwrite(str(still),image):
            raise OSError("Could not save front-foot replay")
        path.replace(destination)
    return dict(video=str(destination),freeze=str(still),width=width,height=output_height,fps=FPS,duration_s=7,
                kind="stride" if window else "landing",freeze_frame=review["frame"])
