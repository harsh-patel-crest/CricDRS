"""Circular loupe and a shared, monotonic audio/video slow-motion clock."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from .zoom_detector import read_frames


def ease(u):
    v = np.clip(u, 0., 1.)
    return v*v*(3.-2.*v)


class Clock:
    """Map output time back to actual input samples, without synthetic video frames."""

    def __init__(self, count, fps, impact, speed=.20, before=.58, after=.56, fade=.15):
        self.fps = fps
        # Source frame boundaries. The derivative of output time is 1/speed.
        dt = (np.arange(count) - impact) / fps
        u = np.abs(dt) / np.where(dt < 0, before, after)
        rate = speed + (1.-speed)*ease((u-.36)/.64)
        self.source = np.arange(count+1) / fps
        edges = np.r_[0., np.cumsum(1./rate)] / fps
        n = round(edges[-1]*fps)
        self.output = edges * ((n/fps) / edges[-1])
        self.indices = np.searchsorted(self.output, (np.arange(n)+.5)/fps, side="right") - 1
        lo, hi = np.interp([impact/fps-before, impact/fps+after], self.source, self.output)
        t = np.arange(n) / fps
        if fade == 0:
            self.strength = ((t >= lo) & (t < hi)).astype(float)
        else:
            # For a very short input, keep the chosen event at full magnification.
            focus = (self.output[impact]+self.output[impact+1])/2
            ramp_in = min(fade, max(1e-6, focus-lo-1/fps))
            ramp_out = min(fade, max(1e-6, hi-focus-1/fps))
            self.strength = ease((t-lo)/ramp_in) * ease((hi-t)/ramp_out)
            if impact == 0:
                self.strength[self.indices == 0] = 1.
            if impact == count-1:
                self.strength[self.indices == impact] = 1.


def visible_after(target, w, h, fps, requested, factor, diameter):
    """Return to the wide shot before a pan takes the striker out of view."""
    margin = min(w,h)*diameter*.34/factor
    f = target.frame
    for i in range(f+1, min(len(target.centers), f+1+round(requested*fps))):
        x, y = target.centers[i]
        if min(x, w-x, y, h-y) < margin:
            return min(requested, max(.1, (i-f)/fps))
    return requested


class Magnifier:
    def __init__(self, w, h, factor=2., diameter=.9):
        self.w, self.h = w, h
        self.factor = factor
        r = self.r = min(round(min(w,h)*diameter/2), (min(w,h)-4)//2)
        self.mask = np.zeros((2*r+1, 2*r+1), dtype=np.uint8)
        cv2.circle(self.mask, (r, r), r, 255, -1)
        self.thickness = max(1, round(min(w,h)/720))

    def draw(self, frame, target, strength):
        if strength <= 0:
            return frame
        dst = frame.copy()
        r = self.r
        # The entire rim stays in the original image. The sampled patch can
        # move independently so a panning striker stays inside the lens.
        bounds = np.array([self.w-1, self.h-1])
        target = np.clip(target, 0, bounds)
        xy = np.rint(np.clip(target, r+1, bounds-r-1)).astype(int)
        inv = 1. / (1. + (self.factor-1.)*strength)
        center = np.clip(xy + (target-xy)*strength, r*inv, bounds-r*inv)
        x, y = xy
        mat = np.array([[inv, 0., center[0]-r*inv], [0., inv, center[1]-r*inv]])
        patch = cv2.warpAffine(frame, mat, (2*r+1, 2*r+1),
                               flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
        view = dst[y-r:y+r+1, x-r:x+r+1]
        cv2.copyTo(patch, self.mask, view)
        # Fade only the rim. Blending the entire patch would double the ball.
        rim = dst if strength == 1 else dst.copy()
        cv2.circle(rim, (int(x), int(y)), r, (255,255,255), self.thickness, cv2.LINE_AA)
        if strength < 1:
            cv2.addWeighted(rim, strength, dst, 1.-strength, 0, dst)
        return dst


def retime_audio(ffmpeg, video, folder, clock):
    """Resample original audio with the same time map. Pitch falls naturally in slow motion."""
    raw, wav = folder/"input.pcm", folder/"retimed.wav"
    hz = 48000
    # Optional audio map. A missing stream should not create a silent soundtrack.
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-i", str(video), "-map", "0:a:0?",
           "-af", "aresample=48000:first_pts=0", "-ac", "2", "-ar", str(hz),
           "-f", "s16le", str(raw)]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode:
        # FFmpeg versions report a missing optional output stream differently.
        probe = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)], capture_output=True)
        if b"Audio:" not in probe.stderr:
            return None
        raise RuntimeError(result.stderr.decode(errors="replace"))
    if not raw.stat().st_size:
        return None
    samples = np.memmap(raw, dtype="<i2", mode="r").reshape(-1, 2)
    n = round(clock.output[-1]*hz)
    with wave.open(str(wav), "wb") as out:
        out.setparams((2, 2, hz, 0, "NONE", "not compressed"))
        for offset in range(0, n, hz):
            times = np.arange(offset, min(offset+hz, n))/hz
            pos = np.interp(times, clock.output, clock.source)*hz
            i = pos.astype(np.int64)
            frac = (pos-i)[:, None]
            a = samples[np.minimum(i, len(samples)-1)]
            b = samples[np.minimum(i+1, len(samples)-1)]
            mixed = a*(1-frac)+b*frac
            mixed[i >= len(samples)] = 0
            out.writeframes(mixed.round().astype("<i2").tobytes())
    del samples
    return wav


def render(video, output, target, width, height, clock, factor, diameter, mute=False):
    """Stream one decoded frame at a time. Publish only completed MP4s."""
    exe = shutil.which("ffmpeg") or get_ffmpeg_exe()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lens = Magnifier(width, height, factor, diameter)
    rate = str(Fraction(clock.fps).limit_denominator(100000))
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        tmp = folder/"result.mp4"
        audio = None if mute else retime_audio(exe, video, folder, clock)
        cmd = [exe, "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", rate, "-i", "pipe:0"]
        if audio:
            cmd += ["-i", str(audio), "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
        j = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i, frame in enumerate(read_frames(video)):
                if i >= len(target.centers) or frame.shape[:2] != (height, width):
                    raise ValueError("Unexpected video length or size change")
                last = None
                while j < len(clock.indices) and clock.indices[j] == i:
                    amount = clock.strength[j]
                    if amount != last:
                        rendered = lens.draw(frame, target.centers[i], amount)
                        last = amount
                    proc.stdin.write(memoryview(rendered))
                    j += 1
        if proc.returncode or j != len(clock.indices):
            raise RuntimeError(f"Incomplete video ({j}/{len(clock.indices)} frames, FFmpeg {proc.returncode})")
        tmp.replace(output)
    return bool(audio)
