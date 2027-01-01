"""Source-aspect delivery replay. All geometry shares the solver's world coordinates."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from imageio_ffmpeg import get_ffmpeg_exe

from .replay_review import replay_review
from .replay_layout import replay_size
from .metrology import (STUMP_HEIGHT, STUMP_CENTER_HALF_W, WICKET_OUTER_HALF_W,
                        BALL_RADIUS_M, DEFAULT_PITCH_LENGTH)

FPS = 30
DURATION = 13



def ease(t, start, end):
    u = min(1., max(0., (t - start) / (end - start)))
    return u * u * (3 - 2 * u)


@dataclass
class Camera:
    eye: np.ndarray
    R: np.ndarray
    f: float
    center: np.ndarray

    def project(self, points):
        xyz = (np.asarray(points) - self.eye) @ self.R.T
        z = xyz[..., 2]
        return self.center + xyz[..., :2] * (self.f / np.maximum(z, .1))[..., None], z

    def blend(self, other, u):
        # Interpolate camera centres and rotations, never screen coordinates.
        delta = cv2.Rodrigues(other.R @ self.R.T)[0]
        rot = cv2.Rodrigues(delta * u)[0] @ self.R
        return Camera(self.eye + (other.eye - self.eye) * u, rot,
                      self.f + (other.f - self.f) * u,
                      self.center + (other.center - self.center) * u)


def orbit(target, yaw, radius, height, focal, center):
    s, c = np.sin(yaw), np.cos(yaw)
    eye = target + np.array([s * radius, -c * radius, height])
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.array([c, s, 0.])
    return Camera(eye, np.array([right, np.cross(forward, right), forward]), focal, center)


MAX_ESTIMATED_BOUNCE_MARGIN_M = 2.5


def estimated_bounce_margin_too_high(estimate):
    """Return True when single-camera bounce-length uncertainty makes 3D replay misleading."""
    margin = (estimate.get("bounce_review") or {}).get("margin_xy_m")
    return bool(margin and len(margin) >= 2 and float(margin[1]) > MAX_ESTIMATED_BOUNCE_MARGIN_M)


def _orbit_scale(width, height):
    return min(width / 720, height / 1280)


def side_view_framing(curves, future, length, width, height):
    """Center the side view on the whole drawn path plus the stumps."""
    ys = [0.0, float(length)]
    for arr in (*curves, future):
        if arr is not None and len(arr):
            a = np.asarray(arr, dtype=float)
            ys.extend([float(np.min(a[:, 1])), float(np.max(a[:, 1]))])
    y_lo = max(-0.5, min(ys))
    y_hi = max(float(length), max(ys))
    span = max(4.0, (y_hi - y_lo) + 1.8)
    side_focal = 870 * _orbit_scale(width, height)
    radius = max(7.7, span / (0.86 * width / side_focal))
    return np.array([0., 0.5 * (y_lo + y_hi), .35]), radius


def view_at(sec, real, length, width, height, bounce_distance, side_target=None, side_radius=None):
    # The initial view is calibrated. Orbit around the striker's wicket,
    # backing off first so the full pitch fits before turning side-on.
    if sec <= 5.05 or sec >= 12.15:
        return real
    stumps_target = np.array([0., length, .28])
    center = np.array([width * .5, height * .505])
    scale = _orbit_scale(width, height)
    if sec <= 7.1:
        high = orbit(stumps_target, 0, length + 20., 5.6, 3050 * scale, center)
        return real.blend(high, ease(sec, 5.05, 6.1))
    a = ease(sec, 7.1, 8.75)
    b = ease(sec, 9.32, 10.97)
    through = a - b
    if side_target is None:
        # Keep the striker's wicket on the right and frame the bounce and impact.
        target = stumps_target
        center += [width * .24 * through, height * .025 * through]
        yaw = np.pi * (.54 * a + .46 * b)
        pullback = .75
    else:
        target = stumps_target * (1 - through) + side_target * through
        center += [0., height * .025 * through]
        yaw = np.pi * (.50 * a + .50 * b)
        pullback = .55
    if side_radius is None:
        side_radius = max(7.7, 1.76 * bounce_distance)
    # Pull back during the turn. The oblique view can span more pixels
    # than either endpoint, particularly for a long post-bounce flight.
    turn_buffer = pullback * bounce_distance * 4 * a * (1 - a)
    return orbit(target, yaw,
                 (length + 20.) * (1 - a) + side_radius * through + 4.5 * b + turn_buffer,
                 5.6 * (1 - a) + 1.18 * through + 2.2 * b,
                 scale * (3050 - 2180 * through - 1875 * b), center)


def fixed(p):
    return np.rint(np.asarray(p) * 16).astype(np.int32)


def polygon(img, pts, color):
    cv2.fillConvexPoly(img, fixed(pts), color, cv2.LINE_AA, shift=4)


def ground(img, cam, length):
    w = WICKET_OUTER_HALF_W
    pts, _ = cam.project([[-w, 0, 0], [w, 0, 0], [w, length, 0], [-w, length, 0]])
    overlay = img.copy()
    polygon(overlay, pts, (255, 89, 69))
    cv2.addWeighted(overlay, .59, img, .41, 0, img)
    for j in [0, 1]:
        cv2.line(img, fixed(pts[j]), fixed(pts[3-j]), (255, 156, 139), 1, cv2.LINE_AA, 4)

    def chalk(x0, y0, x1, y1):
        p, _ = cam.project([[x0,y0,0], [x1,y0,0], [x1,y1,0], [x0,y1,0]])
        polygon(img, p, (247, 250, 255))

    for y, d in ((0, 1), (length, -1)):
        chalk(-1.32, y-.018, 1.32, y+.018)
        chalk(-1.83, y+d*1.22-.018, 1.83, y+d*1.22+.018)
        for side in (-1, 1):
            x = side * 1.32
            chalk(x-.019, y-d*.65, x+.019, y+d*1.22)
            for mark in (.305, .915):
                x = side * mark
                chalk(x-.022, y, x+.022, y+d*(.15 if mark < .4 else 1.22))


def tube(img, points, radii, palette):
    # Tapered cross-sections. Layer progressively narrower bands towards
    # the light for a cylindrical highlight without gaps between samples.
    if len(points) < 2:
        return
    diff = np.gradient(points, axis=0)
    normals = np.column_stack((-diff[:,1], diff[:,0]))
    normals /= np.maximum(.001, np.linalg.norm(normals, axis=1, keepdims=True))
    offsets = normals * radii[:,None]
    for lo, hi, color in palette:
        outline = np.vstack([points + offsets * lo, (points + offsets * hi)[::-1]])
        cv2.fillPoly(img, [fixed(outline)], color, cv2.LINE_AA, shift=4)


WOOD = [(-1.18,1.18,(39,64,98)), (-1,1,(39,96,152)), (-.97,.69,(68,161,222)),
        (-.82,.24,(116,202,248)), (-.6,-.28,(185,237,255))]
RED = [(-1,1,(15,12,137)), (-.86,.69,(26,20,208)), (-.56,.15,(49,43,243))]


def wicket(img, cam, y, scale):
    half = STUMP_CENTER_HALF_W
    def rod(a, b, radius):
        p, depth = cam.project([a, b])
        tube(img, p, np.maximum(.9*scale, radius * cam.f / depth), WOOD)
    for x in sorted((-half, 0, half), key=lambda x: abs(cam.eye[0]-x), reverse=True):
        rod([x,y,0], [x,y,STUMP_HEIGHT], .0175)
    for x in [-half, 0]:
        z = STUMP_HEIGHT + .008
        rod([x,y,z], [x+half,y,z], .007)
        rod([x+.018,y,z], [x+half-.018,y,z], .012)


def path(img, cam, curve, fraction, scale, projected=False):
    u = (len(curve)-1) * fraction
    j = int(u)
    visible = curve[:j+1]
    if u > j:
        visible = np.vstack([visible, curve[j] + (u-j)*(curve[j+1]-curve[j])])
    p, z = cam.project(visible)
    radii = np.clip(.031 * cam.f / np.maximum(.1,z), 2.35*scale, 9*scale)
    if projected:
        # Contrast the extrapolation with the red fitted path.
        tube(img, p, radii * 1.35, [(-1, 1, (32, 48, 64)), (-.72, .72, (53, 202, 255))])
    else:
        tube(img, p, radii, RED)
    return p[-1], z[-1]


def ball(img, xy, radius):
    # The white ball is the moving tip and the final intersection with the wicket plane.
    for shift, factor, color in [(0,1.08,(23,27,106)), (0,.91,(195,203,227)),
                                 (-.12,.74,(241,243,255)), (-.34,.32,(255,255,255))]:
        cv2.circle(img, fixed(xy + radius*shift), round(16*radius*factor), color,
                   -1, cv2.LINE_AA, 4)


def verdict_color(key, value):
    if "UMPIRE" in value or value in ("NO CALL","NO DECISION","UNKNOWN","OUTSIDE","UNCERTAIN"):
        return (211, 122, 6, 239)
    if value in ("HITTING", "OUT", "IN LINE") or (key == "pitching" and value == "OUTSIDE OFF"):
        return (184, 16, 20, 231)
    return (6, 125, 25, 236)


def label_font(size, bold):
    for font in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(font, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def make_card(key, value, width):
    # Render typography once, at double resolution, with a translucent header.
    w, h = round(width*.35), round(width*.128)
    im = Image.new("RGBA", (2*w, 2*h))
    draw = ImageDraw.Draw(im)
    box = (1,1,2*w-2,2*h-2)
    r = round(width*.028)
    draw.rounded_rectangle(box, r, fill=(13,17,22,185))
    draw.rounded_rectangle((1,h,2*w-2,2*h-2), r, fill=verdict_color(key,value),
                           corners=(False,False,True,True))
    draw.rounded_rectangle(box, r, outline=(9,10,12,238), width=max(2,round(width*.006)))
    draw.line((1,h,2*w-2,h), fill=(10,11,14,250), width=max(2,round(width*.005)))
    title = "MODEL CALL" if key == "decision" else key.upper()
    result = value.title().replace("'S", "'s")
    for y, text, bold in [(h*.5,title,False),(h*1.5,result,True)]:
        font = label_font(round(width*(.061 if bold else .064)), bold)
        if font.getlength(text) > 1.88*w:
            font = label_font(int(font.size*1.88*w/font.getlength(text)), bold)
        draw.text((w,y),text,font=font,anchor="mm",fill="white")
    data = np.array(im.resize((w,h),Image.Resampling.LANCZOS))
    return data[:,:,2::-1].astype(np.float32), data[:,:,3:].astype(np.float32)/255


def card_scale(width, height):
    """Leave room for four cards across the top of a landscape replay."""
    return min(height,round(.54*width)) if width>=height else width


def cards(img, sprites, sec):
    h,w = img.shape[:2]
    for j,(rgb,mask) in enumerate(sprites):
        start = 2.42 + j*.60
        u = ease(sec,start,start+.22)
        if u == 0:
            continue
        if w>=h:
            # Keep the centre clear for the far wicket and the start of the path.
            gap = round(.018*w)
            x = round(.03*w) + min(j,3-j)*(rgb.shape[1]+gap)
            if j>=2:
                x = w-x-rgb.shape[1]
            y = round(h*(.04-.02*(1-u)))
        else:
            x = round(w*(.048-.025*(1-u)))
            step = max(.083*h, 1.1*len(rgb))
            y = round(.066*h + step*(3-j))
        region = img[y:y+len(rgb),x:x+rgb.shape[1]]
        alpha = mask*u
        region[:] = rgb*alpha + region*(1-alpha)


def make_notice(width, review, drs):
    text = {
        "estimated": "ESTIMATED 3D   /   CONTACT UNVERIFIED",
        "demo": "REVIEWED DEMO   /   ESTIMATED IMPACT",
        "reviewed": "MODEL RESULT   /   REVIEWED INPUTS",
        "conditional": "AUTO ESTIMATE   /   ASSUMES LEGAL BALL",
        "unverified": "SINGLE CAMERA   /   REVIEW INCONCLUSIVE",
    }[review.basis]
    if review.basis in ("unverified","estimated"):
        whole = drs.get("whole_flight")
        if whole:
            if whole.get("arrival_clamped"):
                prefix = "FULL 3D PATH" if whole["status"] == "full" else "3D PATH PART ESTIMATED"
                text = f"{prefix}   /   CAMERA ENDED EARLY"
            elif whole["status"] == "full":
                text = "FULL 3D PATH   /   CONTACT UNVERIFIED"
            else:
                text = "3D PATH PART ESTIMATED   /   CONTACT UNVERIFIED"
        label = {"wicket_candidate":"POSSIBLE WICKET CONTACT", "bat_candidate":"POSSIBLE BAT CONTACT",
                 "pad_candidate":"POSSIBLE PAD CONTACT", "ambiguous":"CONTACT ORDER UNCLEAR"}.get(
                     drs.get("contact",{}).get("classification"))
        if label:
            text = label + ("   /   ESTIMATED 3D" if review.basis=="estimated" else "   /   NO LBW CALL")
        if review.basis=="estimated" and len(review.future):
            risk = drs.get("projection_check",{}).get("reliability","limited")
            text = ("ESTIMATED 3D   /   GOLD PATH PROJECTED" if risk=="supported"
                    else "ESTIMATED 3D   /   LOW CONFIDENCE PROJECTION")
    font = label_font(round(width * .044), True)
    if font.getlength(text) > width*1.83:
        font = label_font(max(1,int(font.size*width*1.83/font.getlength(text))),True)
    bbox = font.getbbox(text)
    w = (bbox[2] - bbox[0]) // 2 + round(width * .05)
    h = round(width * .053)
    im = Image.new("RGBA", (2*w, 2*h))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((0, 0, 2*w-1, 2*h-1), radius=round(width*.018), fill=(11,19,30,224))
    draw.text((w,h), text, font=font, anchor="mm", fill=(255,214,114))
    data = np.asarray(im.resize((w,h),Image.Resampling.LANCZOS))
    return data[:,:,2::-1].astype(np.float32), data[:,:,3:].astype(np.float32)/255


def make_gap_label(width, gap_m):
    del gap_m  # Avoid displaying an exact meter gap from unverified monocular depth.
    text = "Track ended — depth uncertain"
    font = label_font(round(width * .038), True)
    bbox = font.getbbox(text)
    w = (bbox[2] - bbox[0]) // 2 + round(width * .04)
    h = round(width * .046)
    im = Image.new("RGBA", (2 * w, 2 * h))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((0, 0, 2 * w - 1, 2 * h - 1), radius=round(width * .014),
                           fill=(11, 19, 30, 224), outline=(255, 214, 114, 210),
                           width=max(2, round(width * .004)))
    draw.text((w, h), text, font=font, anchor="mm", fill=(255, 232, 175))
    data = np.asarray(im.resize((w, h), Image.Resampling.LANCZOS))
    return data[:, :, 2::-1].astype(np.float32), data[:, :, 3:].astype(np.float32) / 255


def gap_label_position(background, drawn, label_shape, padding):
    """Prefer the left card margin above the footer, clear of the replay graphics."""
    h, w = drawn.shape[:2]
    gh, gw = label_shape[:2]
    margin = round(w * .048)
    for y in range(h - gh - padding, padding - 1, -(gh + padding)):
        for x in (margin, w - gw - margin, (w - gw) // 2):
            area = np.s_[y - padding:y + gh + padding, x - padding:x + gw + padding]
            if cv2.norm(background[area], drawn[area], cv2.NORM_INF) == 0:
                return x, y
    return None


class PortraitReplay:
    def __init__(self, frames, cal, timing, drs, width=1080, *, full_pitch=False):
        if width < 180 or width % 18:
            raise ValueError("Short edge must be a multiple of 18 and at least 180")
        self.frames = frames
        self.drs = drs
        self.length = float(cal.get("pitch_length_m", DEFAULT_PITCH_LENGTH))
        self.review = replay_review(drs, cal, timing)
        self.impact = int(self.review.video_frame if self.review.video_frame is not None else self.review.frame)
        if not 0 <= self.impact < len(frames):
            raise ValueError("Impact frame is outside the input video")
        self.fps = float(timing["nominal_fps"])
        self.live_end = min(1.85, self.impact/self.fps)
        self.curves = [np.array(drs["curves_3d"]["pre_bounce"],float)]
        if len(self.review.post):
            self.curves.append(self.review.post)
        if not 0 < drs["r_bounce"][1] < self.length+.01:
            raise ValueError("Bounce outside the pitch. Review tracking before rendering.")
        H,W = frames[self.impact].shape[:2]
        self.w, self.h = replay_size(W, H, width)
        self.side_target = self.side_radius = None
        if full_pitch:
            self.side_target, self.side_radius = side_view_framing(
                self.curves, self.review.future, self.length, self.w, self.h
            )
        self.gap_label = None
        if (self.review.basis == "estimated" and not len(self.review.future)
                and len(self.review.post)):
            gap_m = self.length - float(self.review.post[-1, 1])
            if gap_m > 0.5:
                self.gap_label = make_gap_label(width, gap_m)
        self.sprites = [make_card(k, self.review.display_cards[k].upper(), card_scale(self.w,self.h))
                        for k in ("pitching","impact","wickets","decision")]
        K = np.asarray(cal["K"])
        R = cv2.Rodrigues(np.asarray(cal["rvecs"][self.impact]))[0]
        eye = -R.T @ np.asarray(cal["tvecs"][self.impact]).reshape(3)
        # Apply the same uniform fit to the footage and its calibrated camera.
        scale = min(self.w/W, self.h/H)
        shift = .5*np.array([self.w-W*scale, self.h-H*scale])
        self.camera = Camera(eye, R, K[0,0]*scale, K[:2,2]*scale+shift)
        self.affine = np.column_stack([np.eye(2)*scale, shift])
        self.freeze = self.crop(self.impact)
        # A rotating 3D camera cannot keep a flat image of the batter registered.
        # Keep the stadium colours without a misleading second position for the legs.
        backdrop = cv2.resize(self.freeze, (6, 10), interpolation=cv2.INTER_AREA)
        backdrop = cv2.resize(backdrop, (self.w,self.h), interpolation=cv2.INTER_CUBIC)
        self.dim = cv2.addWeighted(backdrop,.28,np.full_like(backdrop,(35,34,16)),.72,0)
        self.notice = make_notice(width, self.review, drs)

    def crop(self, idx):
        return cv2.warpAffine(self.frames[idx],self.affine,(self.w,self.h),
                              flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

    def draw(self, sec):
        if sec < self.live_end:
            idx = round(self.impact - (self.live_end-sec)*self.fps)
            return self.crop(max(0,idx))
        cam = view_at(sec, self.camera, self.length, self.w, self.h,
                      self.length-self.drs["r_bounce"][1], self.side_target, self.side_radius)
        fade = ease(sec, 5.05, 6.10) * (1 - ease(sec, 12.02, 12.29))
        img = cv2.addWeighted(self.freeze, 1-fade, self.dim, fade, 0)
        scale = min(self.w,self.h)/720
        ground(img,cam,self.length)
        a = self.live_end
        show_gap = self.gap_label is not None and sec >= a + .66
        if show_gap:
            # Only inspect the strip between the decision cards and the footer.
            # Keep the original pixels to detect the actual strokes at any camera angle.
            top, bottom = round(self.h * .66), round(self.h * .91)
            background = img[top:bottom].copy()
        near_first = cam.eye[1] > self.length/2
        wicket(img,cam,0 if near_first else self.length,scale)
        # Fitted flight first. Hold at impact before extending to the stumps.
        for curve,start,end in zip(self.curves,[a,a+.47],[a+.47,a+.66]):
            if sec < start:
                break
            tip, depth = path(img,cam,curve,min(1.,(sec-start)/(end-start)),scale)
        if len(self.review.future) and sec >= 3.30:
            tip,depth = path(img,cam,self.review.future,ease(sec,3.30,4.06),scale,projected=True)
        if self.review.marker is not None and sec >= a+.66:
            xy, z = cam.project(self.review.marker)
            radius = max(7*scale, .085*cam.f / max(.1, z))
            for c, width in [((30,30,45), 4), ((255,255,255), 2)]:
                cv2.circle(img, fixed(xy), round(radius*16), c,
                           max(1, round(width*scale)), cv2.LINE_AA, 4)
        if not near_first:
            wicket(img,cam,0,scale)
        else:
            wicket(img,cam,self.length,scale)
        ball(img,tip,np.clip(cam.f*BALL_RADIUS_M/depth,3.45*scale,12*scale))
        if show_gap:
            grgb, gmask = self.gap_label
            position = gap_label_position(background, img[top:bottom], grgb.shape, round(10 * scale))
            if position is not None:
                gx, gy = position
                gh, gw = grgb.shape[:2]
                greg = img[top + gy:top + gy + gh, gx:gx + gw]
                galpha = gmask * ease(sec, a + .66, a + .82)
                greg[:] = grgb * galpha + greg * (1 - galpha)
        opacity = ease(sec,a,a+.15)
        if 12.02 < sec < 12.29:
            opacity *= min(1.,abs(sec-12.15)/.13)
        if opacity < 1:
            cv2.addWeighted(img,opacity,self.freeze,1-opacity,0,img)
        cards(img,self.sprites,sec)
        rgb, mask = self.notice
        x, y = (self.w-rgb.shape[1])//2, round(self.h*.925)
        region = img[y:y+len(rgb), x:x+rgb.shape[1]]
        alpha = mask * ease(sec,a,a+.15)
        region[:] = rgb*alpha + region*(1-alpha)
        return img


def render_broadcast_drs_video(frames,cal,timing,drs,out_mp4_path,pad_info=None,out_width=1080,
                               *, full_pitch=False):
    """Encode a silent 13-second H.264 MP4. Publish only after FFmpeg succeeds."""
    replay = PortraitReplay(frames,cal,timing,drs,out_width,full_pitch=full_pitch)
    dst = Path(out_mp4_path)
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as folder:
        tmp = Path(folder)/"encode.mp4"
        command = [get_ffmpeg_exe(),"-loglevel","error","-f","rawvideo","-pix_fmt","bgr24",
                   "-s",f"{replay.w}x{replay.h}","-r",str(FPS),"-i","pipe:0","-an","-c:v",
                   "libx264","-preset","veryfast","-crf","16","-pix_fmt","yuv420p",
                   "-movflags","+faststart",str(tmp)]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
            for frame in range(FPS*DURATION):
                proc.stdin.write(replay.draw(frame/FPS).tobytes())
        if proc.returncode:
            raise RuntimeError(f"FFmpeg failed with code {proc.returncode}")
        tmp.replace(dst)
