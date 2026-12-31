"""Full-frame run-out replay using only pictures from the source clip."""
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw

from .portrait import FPS, label_font


DURATION = 13


def sequence(review):
    """Slow approach, forward and reverse steps, closer timing review, then a hold."""
    slow = review["slow_frames"]
    steps = review["step_frames"]
    key = review["frame"]
    pivot = steps.index(key)
    for n in range(4*FPS):
        # Use source times here so a repeated video frame cannot speed up the throw.
        target = slow[0] + (slow[-1]-slow[0])*n/(4*FPS-1)
        yield "slow", min(slow, key=lambda i: abs(i-target))
    for phase, duration, offsets in (
        ("step", 4, [-4,-3,-2,-1,0,0,1,2,3,4,3,2,1,0,-1,-2,-3,-4]),
        ("review", 3, [-2,-1,0,0,1,2,2,1,0,0]),
    ):
        for n in range(duration*FPS):
            offset = offsets[n*len(offsets)//(duration*FPS)]
            yield phase, steps[max(0, min(len(steps)-1, pivot+offset))]
    for _ in range(2*FPS):
        yield "freeze", key


def replay_size(width, height, short_edge):
    """Preserve the decoded orientation and round to even dimensions for YUV 4:2:0."""
    scale = short_edge / min(width, height)
    return 2 * round(width * scale / 2), 2 * round(height * scale / 2)


def decision_frame(frame, review):
    """Paint a compact call on a copy, leaving the replay and evidence still clean."""
    call = review["decision"] or "INCONCLUSIVE"
    estimated = review["status"] == "estimated"
    colour = {"OUT": "#b51e37", "NOT OUT": "#006748"}.get(call, "#373737")
    height, width = frame.shape[:2]
    unit = min(width, height)
    size = round(unit*(.058 if review["decision"] else .041))
    font = label_font(size, True)
    small = label_font(round(.026*unit), True)
    w = round(max(font.getlength(call), small.getlength("ESTIMATE") if estimated else 0)+.08*unit)
    h = round((.137 if estimated else .097)*unit)
    badge = Image.new("RGBA", (w, h))
    draw = ImageDraw.Draw(badge)
    draw.rounded_rectangle((0, 0, w-1, h-1), radius=round(.018*unit), fill=colour)
    if estimated:
        draw.text((w/2, .23*h), "ESTIMATE", font=small, fill="white", anchor="mm")
    draw.text((w/2, (.64 if estimated else .47)*h), call, font=font, fill="white", anchor="mm")
    x = (width-w)//2
    y = height-h-round(.06*unit) if height > width else round(.05*unit)
    output = frame.copy()
    patch = Image.fromarray(cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2RGB))
    patch.paste(badge, mask=badge)
    output[y:y+h, x:x+w] = cv2.cvtColor(np.asarray(patch), cv2.COLOR_RGB2BGR)
    return output


def render(frames, review, info, directory, prefix, short_edge):
    width, height = replay_size(info["width"], info["height"], short_edge)
    destination = directory / f"{prefix}_runout_replay.mp4"
    still = directory / f"{prefix}_runout_freeze.png"
    interpolation = cv2.INTER_AREA if width <= info["width"] else cv2.INTER_LINEAR
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "replay.mp4"
        png = Path(tmp) / "freeze.png"
        cmd = [get_ffmpeg_exe(), "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        previous = None
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for phase, index in sequence(review):
                key = (index, phase == "freeze")
                if previous != key:
                    frame = frames[index]
                    if frame.shape[1::-1] != (width, height):
                        frame = cv2.resize(frame, (width, height), interpolation=interpolation)
                    displayed = decision_frame(frame, review) if phase == "freeze" else frame
                    buf = displayed.tobytes()
                    previous = key
                proc.stdin.write(buf)
        if proc.returncode:
            raise RuntimeError(f"Run-out encoding failed ({proc.returncode})")
        # The final hold and the saved still use the same full source frame.
        if not cv2.imwrite(str(png), frame):
            raise OSError("Could not save the run-out freeze frame")
        path.replace(destination)
        png.replace(still)
    return dict(video=str(destination), freeze=str(still), width=width, height=height,
                fps=FPS, duration_s=DURATION, synchronized_crops=False)
