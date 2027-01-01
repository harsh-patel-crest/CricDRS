"""Source-aspect Wide replay. Read existing evidence without re-running any decision."""
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw

from .creases import OFFSET
from .replay_layout import replay_size
from .wide_recovery import _registration
from .metrology import BALL_RADIUS_M, STUMP_CENTER_HALF_W, STUMP_HEIGHT
from .portrait import (FPS, RED, ball, card_scale, cards, ease, fixed, ground, label_font,
                       path, tube, verdict_color, wicket)

DURATION = 12
# BGR, shared by the pitch, legends and measurements.
WHITE = (245, 247, 241)
MUTED = (193, 183, 166)
GOLD = (90, 202, 255)
BLUE = (255, 177, 83)
GREEN = (156, 228, 85)
INK = (33, 23, 13)


@lru_cache(maxsize=32)
def _font(size, bold):
    return label_font(size, bold)


def _project(cal, i, xyz):
    return cv2.projectPoints(np.asarray(xyz, float), np.asarray(cal["rvecs"][i]),
                             np.asarray(cal["tvecs"][i]), np.asarray(cal["K"]),
                             np.asarray(cal["dist"]))[0].reshape(-1, 2)


def _flight(track, crossing):
    """Only validated positions before the crease. Never include a wicket projection."""
    curves = (track or {}).get("curves_3d", {})
    if "pre_bounce" not in curves or "post_to_impact" not in curves:
        return None
    pre = np.asarray(curves["pre_bounce"], float)
    post = np.asarray(curves["post_to_impact"], float)
    if (not len(pre) or not len(post) or not post[0,1] <= crossing[1] <= post[-1,1]
            or not np.all(np.diff(post[:,1]) > 0)):
        return None
    return np.vstack((pre, post[post[:,1] < crossing[1]], crossing))


class CreaseCamera:
    """Orthographic orbit. Both endpoints have identical lateral scale and handedness."""
    def __init__(self, tilt, target, scale, centre):
        self.f = scale
        self.eye = np.array([0., -1., 0.])
        self.target = np.asarray(target)
        self.centre = np.asarray(centre)
        self.axes = np.array([[1.,0.,0.], [0.,-np.sin(tilt),-np.cos(tilt)]])

    def project(self, points):
        uv = (np.asarray(points) - self.target) @ self.axes.T
        return self.centre + self.f*uv, np.ones(uv.shape[:-1])


class OverlayCamera:
    """A cropped, registered copy of the camera used to recover the crossing.

    Move continuously to a parallel front view by rotating around the crease
    and reducing inverse distance to zero. Keep lens distortion in the filmed
    view and remove it only as the footage fades.
    """
    def __init__(self, cal, index, affine, target, front, turn=0.):
        self.target = target
        k = np.asarray(cal["K"], float)
        rotation = cv2.Rodrigues(np.asarray(cal["rvecs"][index],float))[0]
        origin = rotation @ target + np.asarray(cal["tvecs"][index]).reshape(3)
        if origin[2] <= 0:
            raise ValueError("Crease is behind the camera")
        self.eye = target - rotation.T @ origin
        normal = np.vstack((front.axes, np.cross(*front.axes)))
        delta = cv2.Rodrigues(normal @ rotation.T)[0]
        self.rotation = cv2.Rodrigues(turn*delta)[0] @ rotation
        self.offset = (1-turn)*origin[:2]/origin[2]
        self.inverse = (1-turn)/origin[2]
        self.dist = (1-turn)*np.asarray(cal["dist"],float)
        self.centre = (1-turn)*(affine @ np.r_[k[:2,2],1.]) + turn*front.centre
        self.matrix = (1-turn)*(affine[:,:2] @ k[:2,:2]) + turn*front.f*origin[2]*np.eye(2)
        self.distance = origin[2]
        self.f = np.linalg.norm(self.matrix[:,0])

    def project(self, points):
        relative = (np.asarray(points)-self.target) @ self.rotation.T
        z = np.maximum(.001,1.+relative[...,2]*self.inverse)
        uv = (self.offset+relative[...,:2]/self.distance)/z[...,None]
        if self.dist.any():
            flat = uv.reshape(-1,2)
            xyz = np.column_stack((flat,np.ones(len(flat))))
            uv = cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),np.eye(3),self.dist)[0].reshape(uv.shape)
        return self.centre+uv @ self.matrix.T, z*self.distance


def _card(title, value, width, fill):
    """Use the LBW card layout with neutral measurement colours."""
    w,h = round(width*.35),round(width*.128)
    image = Image.new("RGBA",(2*w,2*h))
    draw = ImageDraw.Draw(image)
    box = (1,1,2*w-2,2*h-2)
    radius = round(width*.028)
    draw.rounded_rectangle(box,radius,fill=(13,17,22,207))
    draw.rounded_rectangle((1,h,2*w-2,2*h-2),radius,fill=fill,corners=(False,False,True,True))
    draw.rounded_rectangle(box,radius,outline=(9,10,12,238),width=max(2,round(width*.006)))
    draw.line((1,h,2*w-2,h),fill=(10,11,14,250),width=max(2,round(width*.005)))
    for y,text,bold in [(h*.5,title,False),(h*1.5,value,True)]:
        font = _font(round(width*.062),bold)
        if font.getlength(text)>1.86*w:
            font = _font(max(1,int(font.size*1.86*w/font.getlength(text))),bold)
        draw.text((w,y),text,font=font,anchor="mm",fill="white")
    data = np.array(image.resize((w,h),Image.Resampling.LANCZOS))
    return data[:,:,2::-1].astype(np.float32),data[:,:,3:].astype(np.float32)/255


class WideReplay:
    def __init__(self, frames, cal, timing, extra, track=None, width=720):
        if width < 180 or width % 18 or not frames:
            raise ValueError("Expected video frames and a short edge divisible by 18")
        h,w = frames[0].shape[:2]
        self.w, self.h = replay_size(w,h,width)
        # Centre the 720 x 1280 measurement diagram. Labels can use extra width.
        self.s = min(self.w/720,self.h/1280)
        self.ui = min(width/720,1.4*self.s)
        self.top = self.h/2-640*self.s
        self.base_scale = min(self.w/w,self.h/h)
        self.frames, self.cal = frames, cal
        self.fps = float(timing["nominal_fps"])
        self.r = r = extra["reviews"]["wide"]
        self.provisional = bool(r.get("provisional"))
        self.point = r.get("passage") if self.provisional else extra["delivery_evidence"].get("passage")
        self.image = r.get("image_track") or {}
        self.curve = None
        self.crossing = None
        self.hand = extra.get("review_inputs", {}).get("hand") or (r.get("batter") or {}).get("hand_estimate")
        self.status = r.get("decision") or {
            "candidate":"WIDE CANDIDATE", "withheld":"REVIEW WITHHELD"
        }.get(r["status"], "REVIEW UNAVAILABLE")
        self.diagnostic = r.get("image_tracking", {})
        self.idx = len(frames)//2
        window = self.diagnostic.get("time_range_s")
        if window and "t_true" in timing:
            self.idx = int(np.argmin(abs(np.asarray(timing["t_true"])-np.mean(window))))
        if self.point and "frame" in r:
            self._setup(track)
        else:
            self.point = None
        self.mode = ("source_only" if not self.point else
                     "estimated_crossing" if self.provisional else "tracked_crossing")

    def _setup(self, track):
        p, r = self.point, self.r
        self.length = float(self.cal["pitch_length_m"])
        self.depth = self.length-OFFSET
        self.idx = int(p["frame"])
        self.crossing = np.asarray(p["xyz_m"],float)
        self.x, _, self.z = self.crossing
        self.dx, self.dz = p["margin_x_m"], p.get("margin_z_m")
        if (not 0 <= self.idx < len(self.frames) or self.idx != r["frame"]
                or not np.isfinite(self.crossing).all() or abs(self.crossing[1]-self.depth) > .001
                or self.z < 0 or self.dx < 0):
            raise ValueError("Invalid Wide crossing or exposure")
        if self.provisional:
            self.pixel = np.asarray(self.image["pixel"], float)
        else:
            self.pixel = _project(self.cal,self.idx,self.crossing)[0]
            self.curve = _flight(track,self.crossing)
        self.sign = r.get("leg_sign")
        self.guides = {}
        for direction in (-1,1):
            leg = direction == self.sign
            protected = r.get("protected_m") if leg else None
            name = "Leg marker" if protected else ("Off guide" if self.sign and not leg else "Guide")
            self.guides[direction] = (direction*(protected or r["guide_m"]),name)
        self.line, self.line_name = self.guides[1 if self.x > 0 else -1]
        self.fixed_line = self.line
        self.fixed_gap = abs(self.x)-abs(self.line)-BALL_RADIUS_M
        self.adjusted = r["effective_guide_m"] > abs(self.line)+1e-6 and r["side"] != "unknown"
        if self.adjusted:
            self.line = np.sign(self.line)*r["effective_guide_m"]
            self.line_name = "Adjusted"
        self.height = r.get("type") == "height"
        self.head = r.get("height",{}).get("head_m")
        self.shoulder = r.get("height",{}).get("shoulder_m")
        self.clearance = ((self.z-self.head) if self.height and self.head is not None
                          else abs(self.x)-abs(self.line))-BALL_RADIUS_M
        self.edge_margin = self.dz if self.height else self.dx
        self.spans = [(r.get("release_legs_m"),BLUE),(r.get("crossing_legs_m"),GREEN)]
        self.px = min(205.,310/max(1.5,abs(self.x)+self.dx+.12,abs(self.line)+.15),
                      312/max(1.5,self.z+(self.dz or 0),self.head or 0))
        self.anchor = self.image.get("anchor",self.idx) if self.provisional else self.idx
        transform = self.image.get("transform",np.eye(2,3)) if self.provisional else np.eye(2,3)
        self.registration = np.asarray(transform,float)
        self.target = np.array([0., self.depth, 0.])
        axis = _project(self.cal,self.anchor,[self.target,self.target+[1.,0.,0.],[0.,0.,0.]])
        axis = axis @ self.registration[:,:2].T + self.registration[:,2]
        self.centre = axis[0]
        self.scale = np.linalg.norm(axis[1]-axis[0])
        self.zoom_scale = max(self.base_scale,min(self.base_scale*5,self.s*self.px/self.scale))
        self.trail = self._observations() if self.provisional else np.empty((0,2))
        self.freeze = self._source(self.idx,0)
        backdrop = cv2.resize(self.freeze,(6,10),interpolation=cv2.INTER_AREA)
        backdrop = cv2.resize(backdrop,(self.w,self.h),interpolation=cv2.INTER_CUBIC)
        self.dim = cv2.addWeighted(backdrop,.28,np.full_like(backdrop,(35,34,16)),.72,0)
        self.sprites = self._sprites()

    def _sprites(self):
        def cm(value,err,signed=False):
            text = f"{value*100:+.0f}" if signed else f"{value*100:.0f}"
            return text+(f" ± {err*100:.0f}" if err is not None else "")+" cm"
        side = "Height" if self.height else {"leg":"Leg side","off":"Off side"}.get(self.r["side"],"Unknown")
        color = (21,84,151,238)
        status = verdict_color("wide","UNCERTAIN" if self.r.get("decision") is None else
                               "OUT" if self.status=="WIDE" else "SAFE")
        hand = " / "+self.hand+(" est." if self.r.get("hand_source")=="estimated" else "") if self.hand else ""
        size = card_scale(self.w,self.h)
        return [_card("FROM MIDDLE",cm(abs(self.x),self.dx),size,color),
                _card("BALL HEIGHT",cm(self.z,self.dz),size,color),
                _card("ADJUSTED GAP" if self.adjusted and not self.height else "EDGE GAP",
                      cm(self.clearance,self.edge_margin,True),size,color),
                _card(side.upper()+hand,self.status.title(),size,status)]

    def _observations(self):
        # Register earlier observations to the freeze frame before drawing
        # their image trail. Never turn this evidence into a 3D flight.
        rows = [row for row in self.image.get("observations",[]) if row["frame"]<=self.idx]
        if len(rows)<2:
            return np.empty((0,2))
        transforms = _registration(self.frames,self.anchor,[r["frame"] for r in rows],
                                    _project(self.cal,self.anchor,[0.,self.depth,.55])[0],
                                    self.scale)
        points = []
        for row in sorted(rows,key=lambda r:r["frame"]):
            i = row["frame"]
            if i==self.idx:
                continue
            if i in transforms:
                xy = cv2.invertAffineTransform(transforms[i]) @ np.r_[row["pixel"],1.]
                points.append(self.registration @ np.r_[xy,1.])
            else:
                points.clear()
        return np.asarray(points+[self.pixel])

    def _transform(self,factor,delta):
        # Clamp intentional zooms and centre any subpixel rounding margin.
        h,w = self.frames[self.idx].shape[:2]
        margin = np.array([self.w,self.h])-factor*np.array([w,h])
        shift = np.where(margin>0,margin/2,np.clip(delta,margin,0.))
        return np.column_stack((np.eye(2)*factor,shift))

    def _affine(self,zoom):
        factor = (1-zoom)*self.base_scale+zoom*self.zoom_scale
        end = self.camera(5).centre-self.centre*self.zoom_scale
        return self._transform(factor,zoom*end)

    def _source(self,idx,zoom):
        return cv2.warpAffine(self.frames[idx],self._affine(zoom),(self.w,self.h),
                              borderMode=cv2.BORDER_REPLICATE)

    def overlay_camera(self,zoom,turn=0.):
        affine = self._affine(zoom) @ np.vstack([self.registration,[0.,0.,1.]])
        return OverlayCamera(self.cal,self.anchor,affine,self.target,self.camera(5),turn)

    def camera(self, sec):
        a = ease(sec,6.5,7.65)
        zoom = ease(sec,9.,9.85)
        # The close-up measures the nearest edge against the applicable guide.
        if self.height:
            a *= 1-zoom
            middle = self.x*zoom
            target_z = (self.z+(self.head or self.z))*.5
            scale = min(490, 310/(abs(self.clearance)+.35))
        else:
            lo,hi = min(self.line,self.fixed_line,self.x),max(self.line,self.fixed_line,self.x)
            middle = (lo+hi)*.5*zoom
            target_z = 0
            scale = min(550, 535/(hi-lo+self.dx+.32))
        centre_y = (1-zoom)*840 + zoom*760
        return CreaseCamera(np.pi*.5*a, (middle,self.depth,target_z*zoom),
                            self.s*((1-zoom)*self.px+zoom*scale),
                            np.array([self.w/2,self.top+centre_y*self.s]))

    def _text(self, im, txt, x, y, size, color=WHITE, bold=False, anchor="lm", limit=None):
        # Cache only the fonts. Text is alpha-composited in its own small rectangle.
        scale = self.ui
        font = _font(max(5,round(size*scale)),bold)
        if limit and font.getlength(txt) > limit*scale:
            size *= limit*scale/font.getlength(txt)
            font = _font(max(5,round(size*scale)),bold)
        left,top,right,bottom = font.getbbox(txt,anchor=anchor)
        x,y = round(x),round(y)
        x0,y0 = max(0,x+left-2),max(0,y+top-2)
        x1,y1 = min(self.w,x+right+2),min(self.h,y+bottom+2)
        if x0>=x1 or y0>=y1:
            return
        tile = Image.fromarray(im[y0:y1,x0:x1])
        ImageDraw.Draw(tile).text((x-x0,y-y0),txt,fill=color,font=font,anchor=anchor)
        im[y0:y1,x0:x1] = np.asarray(tile)

    def _line(self,im,a,b,color,width=2,dashed=False):
        a,b = np.asarray(a),np.asarray(b)
        thick = max(1,round(width*self.s))
        n = max(1,round(np.linalg.norm(b-a)/(16*self.s))) if dashed else 1
        for k in range(n):
            cv2.line(im,fixed(a+(b-a)*k/n),fixed(a+(b-a)*(k+(.57 if dashed else 1))/n),
                     color,thick,cv2.LINE_AA,4)

    def _live(self,sec):
        # Keep the original footage for deliveries with no supported crossing.
        h,w = self.frames[0].shape[:2]
        end = min(len(self.frames)-1,self.idx+round(self.fps*.23)) if self.diagnostic else len(self.frames)-1
        start = max(0,end-round(1.1*self.fps))
        i = round(start+(end-start)*min(1,sec/5))
        focus = np.array([w/2,h/2])
        factor = self.base_scale
        if self.diagnostic and sec>=5:
            i = round(end-(end-start)*.67*(1-min(1,(sec-5)/5.6)))
            a = ease(sec,5,5.55)
            if self.cal is not None and self.cal["valid_pose"][self.idx]:
                target = _project(self.cal,self.idx,[0.,self.cal["pitch_length_m"]-OFFSET,.6])[0]
                focus = (1-a)*focus+a*target
            factor *= 1+1.6*a
        affine = self._transform(factor,np.array([self.w/2,self.h/2])-focus*factor)
        img = cv2.warpAffine(self.frames[i],affine,(self.w,self.h),borderMode=cv2.BORDER_REPLICATE)
        # Leave the score strip of landscape broadcasts unobstructed.
        self._badge(img,self.status,360,60 if self.w>self.h else 1218)
        if sec>5.7:
            reason = self.diagnostic.get("reason") or next(iter(self.r.get("reasons",[])),None)
            if reason == "Insufficient moving ball observations across crease window":
                reason = "Ball could not be tracked through the crease"
            self._badge(img,reason or "No supported crease crossing",360,
                        130 if self.w>self.h else 1168,WHITE)
        return img

    def _badge(self,img,text,x,y,color=GOLD,size=18,limit=640):
        font = _font(max(5,round(size*self.ui)),True)
        w = min(limit*self.ui,font.getlength(text))*.5+12*self.ui
        h = (size*.5+10)*self.ui
        x = self.w/2+(x-360)*self.ui
        y = self.top+y*self.s
        x0,x1 = max(0,round(x-w)),min(self.w,round(x+w))
        y0,y1 = max(0,round(y-h)),min(self.h,round(y+h))
        if x0>=x1 or y0>=y1:
            return
        region = img[y0:y1,x0:x1]
        cv2.addWeighted(region,.12,np.full_like(region,INK),.88,0,region)
        self._text(img,text,x,y,size,color,True,"mm",limit)

    def _legs(self,img,cam):
        # The observations describe outer ankle edges only. Use ghosted lower
        # legs in the crease plane, never claim measured knee or foot depth.
        for span,color in self.spans:
            if span is None:
                continue
            overlay = img.copy()
            width = min(.095,(span[1]-span[0])*.44)
            for x in (span[0]+width/2,span[1]-width/2):
                axis = cam.project([(x,self.depth,.05),(x,self.depth,.25),
                                    (x,self.depth,.48)])[0]
                for a,b,radius in ((0,1,width*.8),(1,2,width)):
                    cv2.line(overlay,fixed(axis[a]),fixed(axis[b]),color,
                             max(1,round(radius*cam.f)),cv2.LINE_AA,4)
                cv2.ellipse(overlay,fixed(axis[0]),(round(width*cam.f*8),round(.075*cam.f*16)),
                            0,0,360,color,-1,cv2.LINE_AA,4)
            cv2.addWeighted(overlay,.38,img,.62,0,img)
            p,q = cam.project([(x,self.depth,.015) for x in span])[0]
            self._line(img,p,q,color,5)

    def _guides(self,img,cam):
        d = self.depth
        def line(x,color,height):
            a,b,c = cam.project([(x,self.length,0.),(x,d,0.),(x,d,height)])[0]
            for p,q in ((a,b),(b,c)):
                self._line(img,p,q,INK,5,True)
                self._line(img,p,q,color,2.8,True)
        for x,_ in self.guides.values():
            line(x,GOLD,1.50)
        if self.adjusted:
            line(self.line,BLUE,1.3)
        if self.height:
            for z in (self.head,self.shoulder):
                if z is not None:
                    a,b = cam.project([(-1.7,d,z),(1.7,d,z)])[0]
                    self._line(img,a,b,GOLD,2,True)

    def _marker(self,img,cam):
        p,depth = cam.project(self.crossing)
        foot = cam.project(self.target+[self.x,0.,0.])[0]
        self._line(img,foot,p,INK,3.5,True)
        self._line(img,foot,p,WHITE,1.5,True)
        angles = np.linspace(0,2*np.pi,80)
        ring = np.column_stack((self.x+self.dx*np.cos(angles),np.full_like(angles,self.depth),
                                self.z+(self.dz or 0)*np.sin(angles)))
        outline = fixed(cam.project(ring)[0])
        layer = img.copy()
        cv2.fillConvexPoly(layer,outline,GOLD,cv2.LINE_AA,4)
        cv2.addWeighted(layer,.18,img,.82,0,img)
        cv2.polylines(img,[outline],True,GOLD,max(1,round(2*self.s)),cv2.LINE_AA,4)
        for x in (self.x-self.dx,self.x+self.dx):
            a = cam.project((x,self.depth,self.z))[0]
            self._line(img,a-[0,6*self.s],a+[0,6*self.s],GOLD)
        radius = max(5*self.s,BALL_RADIUS_M*cam.f/depth)
        cv2.circle(img,fixed(p),round(16*radius*1.2),(24,20,177),-1,cv2.LINE_AA,4)
        ball(img,p,radius)

    def _trace(self,img,cam,fraction,zoom,turn):
        if self.curve is not None:
            tip,depth = path(img,cam,self.curve,fraction,self.s)
            if fraction<1:
                ball(img,tip,np.clip(BALL_RADIUS_M*cam.f/depth,3.45*self.s,12*self.s))
        elif len(self.trail)>1 and turn<.3:
            # The red trace is in image space and must fade with its source.
            affine = self._affine(zoom)
            points = self.trail @ affine[:,:2].T + affine[:,2]
            n = 1+round((len(points)-1)*fraction)
            radius = max(2.35*self.s,.031*cam.f/cam.distance)
            layer = img.copy() if turn else img
            tube(layer,points[:n],np.full(n,radius),RED)
            if turn:
                alpha = ease(turn,0,.3)
                cv2.addWeighted(layer,1-alpha,img,alpha,0,img)
            if fraction<1:
                ball(img,points[n-1],1.25*radius)
        if fraction>=1:
            self._marker(img,cam)

    def _measure(self,img,cam):
        if self.height:
            if self.head is None:
                return
            y0,y1 = cam.project([(self.x,self.depth,z)
                                 for z in (self.z-BALL_RADIUS_M,self.head)])[0][:,1]
            x = self.w/2+110*self.ui
            self._line(img,(x,y0),(x,y1),WHITE)
            for y in (y0,y1):
                self._line(img,(x-8*self.s,y),(x+8*self.s,y),WHITE)
            self._badge(img,f"{self.clearance*100:+.0f} cm",576,
                        ((y0+y1)/2-self.top)/self.s,WHITE,25,147)
        else:
            edge = self.x - np.sign(self.line)*BALL_RADIUS_M
            left,right = sorted(cam.project([(x,self.depth,0) for x in (edge,self.line)])[0][:,0])
            y = self.top+630*self.s
            self._line(img,(left,y),(right,y),WHITE)
            for x in (left,right):
                self._line(img,(x,y-8*self.s),(x,y+8*self.s),WHITE)
                self._line(img,(x,y+8*self.s),(x,self.top+735*self.s),WHITE,1,True)
            self._badge(img,f"{self.clearance*100:+.0f} cm",360,580,WHITE,28)

    def _labels(self,img,sec,cam):
        if sec>=5:
            if sec<=6.5 or 7.65<=sec<=9.0:
                for guide,name in self.guides.values():
                    u = 360+(cam.project((guide,self.depth,0))[0][0]-self.w/2)/self.ui
                    slot = np.clip(u,119,238) if guide<0 else np.clip(u,482,601)
                    self._badge(img,f"{name}  {100*abs(guide):g} cm",slot,913,GOLD,18,208)
                for (span,color),label,x in zip(self.spans,("Release","Crossing"),(201,519)):
                    text = label+(" unavailable" if span is None else " legs")
                    self._badge(img,text,x,991,color if span is not None else MUTED,18,266)
                if self.height and sec<=6.5:
                    for z,name in ((self.head,"Head"),(self.shoulder,"Shoulder")):
                        if z is not None:
                            y = (cam.project((0,self.depth,z))[0][1]-self.top)/self.s
                            self._badge(img,f"{name} {z*100:.0f} cm",560,y,GOLD,16,205)
            if sec>=9.85:
                self._measure(img,cam)
                if self.adjusted and not self.height:
                    self._badge(img,f"Fixed  {abs(self.fixed_line)*100:.1f} cm    /    gap {100*self.fixed_gap:+.1f} cm",
                                360,913,GOLD,21)
                    self._badge(img,f"Adjusted  {abs(self.line)*100:.1f} cm    /    gap {100*self.clearance:+.1f} cm",
                                360,978,BLUE,21)
                else:
                    label = ("Bottom of ball to upright head" if self.height else
                             f"Near edge to {self.line_name.lower()}   /   {100*abs(self.line):g} cm")
                    self._badge(img,label,360,913,WHITE,22)
            title = "FRONT VIEW" if sec<7.07 else "TOP VIEW" if sec<9.45 else "CLEARANCE"
            self._badge(img,title+"   /   POPPING CREASE",360,1100,WHITE,20)
        basis = "ESTIMATED CROSSING" if self.provisional else "TRACKED CROSSING"
        if self.r.get("full_toss"):
            basis = "POSSIBLE FULL TOSS   /   VERIFY WAIST HEIGHT"
        elif self.r["side"]=="leg" and self.spans[0][0] is None:
            basis += "   /   RELEASE STANCE UNKNOWN"
        elif self.provisional:
            basis += "   /   VERIFY CONTACT AND LEGALITY"
        self._badge(img,basis,360,1208,GOLD,17)

    def _scene(self,sec):
        zoom = ease(sec,2.75,3.76)
        turn = ease(sec,4.3,5.)
        if turn<1:
            cam = self.overlay_camera(zoom,turn)
            source = self._source(self.idx,zoom) if zoom else self.freeze
            img = cv2.addWeighted(source,1-turn,self.dim,turn,0)
        else:
            cam = self.camera(sec)
            img = self.dim.copy()
        ground(img,cam,self.length)
        wicket(img,cam,self.length,self.s)
        self._guides(img,cam)
        if turn==1:
            self._legs(img,cam)
        if sec>=7.3:
            for x in (-STUMP_CENTER_HALF_W,0,STUMP_CENTER_HALF_W):
                p = cam.project((x,self.length,STUMP_HEIGHT))[0]
                cv2.circle(img,fixed(p),round(.018*cam.f*16),(126,207,254),-1,cv2.LINE_AA,4)
        if turn==0:
            wicket(img,cam,0,self.s)
        self._trace(img,cam,ease(sec,1.85,2.60),zoom,turn)
        if sec<2.:
            weight = ease(sec,1.85,2.)
            cv2.addWeighted(img,weight,self.freeze,1-weight,0,img)
        # Keep the cards off the striker until the camera has moved closer.
        card_area = img if self.w>=self.h else img[:max(self.w+1,round(self.h*.93))]
        cards(card_area,self.sprites,2.42+(sec-2.85)*1.5)
        if sec>=2.:
            self._labels(img,sec,cam)
        return img

    def draw(self,sec):
        if not self.point:
            return self._live(sec)
        if sec<1.85:
            idx = max(0,round(self.idx-(1.85-sec)*self.fps))
            img = self._source(idx,0)
            history = self.r.get("guide_history", ())
            if history and self.r["side"]=="off" and self.cal["valid_pose"][idx]:
                # Use only measurements available at this exposure, never the final shift.
                current = max([abs(self.fixed_line)] + [g for i,g in history if i <= idx])
                affine = self._affine(0)
                for x,color in ((self.fixed_line,GOLD),(np.sign(self.fixed_line)*current,BLUE)):
                    if color == BLUE and current <= abs(self.fixed_line)+1e-6:
                        continue
                    uv = _project(self.cal,idx,[(x,self.depth,0.),(x,self.depth,1.65)])
                    a,b = uv @ affine[:,:2].T + affine[:,2]
                    self._line(img,a,b,color,2,True)
                self._badge(img,f"Fixed {100*abs(self.fixed_line):.1f} cm   /   Reach {100*current:.1f} cm",
                            360,1170,WHITE,21)
            return img
        if sec<=11.1:
            return self._scene(sec)
        # Finish on the registered freeze as in the LBW replay.
        back = ease(sec,11.1,11.55)
        source = self._scene(4.29)
        if back==1:
            return source
        return cv2.addWeighted(self._scene(11.),1-back,source,back,0)

    def encode(self, destination):
        """Publish only a complete H.264 video. Reuse identical held views."""
        dst = Path(destination)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            output = Path(tmp)/"wide.mp4"
            cmd = [get_ffmpeg_exe(),"-loglevel","error","-f","rawvideo","-pix_fmt","bgr24",
                   "-s",f"{self.w}x{self.h}","-r",str(FPS),"-i","pipe:0","-an","-c:v",
                   "libx264","-preset","veryfast","-crf","16","-pix_fmt","yuv420p",
                   "-movflags","+faststart",str(output)]
            last = None
            with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
                for n in range(FPS*DURATION):
                    t = n/FPS
                    if self.point:
                        if 5 <= t <= 6.5:
                            t = 5.
                        elif 7.65 <= t <= 9.:
                            t = 8.
                        elif 9.85 <= t <= 11.1:
                            t = 11.
                        elif t >= 11.55:
                            t = 11.6
                    elif t >= 10.6:
                        t = 11.
                    if t != last:
                        data = self.draw(t).tobytes()
                        last = t
                    proc.stdin.write(data)
            if proc.returncode:
                raise RuntimeError(f"FFmpeg exited with code {proc.returncode}")
            output.replace(dst)


def save_wide_replay(extra, frames, cal, timing, directory, prefix, track=None, width=720):
    """Add a separate output only for requested Wide reviews."""
    review = extra.get("reviews",{}).get("wide")
    if not review or not frames:
        return
    try:
        replay = WideReplay(frames,cal,timing,extra,track,width)
        dst = Path(directory)/f"{prefix}_wide_replay.mp4"
        replay.encode(dst)
        review["replay"] = dict(video=str(dst), mode=replay.mode,
                                crossing_frame=replay.idx if replay.point else None,
                                duration_s=DURATION, width=replay.w, height=replay.h)
        print(f"[Wide replay] {dst} ({replay.mode})")
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, cv2.error) as exc:
        # Optional rendering must never discard completed LBW and Bowled evidence.
        review["replay_error"] = str(exc)
        print(f"[Wide replay] Could not render: {exc}")
