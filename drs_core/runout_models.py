"""Check proposed side-view events with local stump and cricket-ball models."""
from pathlib import Path

from .inference import InferenceDevice, YoloDetector
from .metrology import StumpMetrology
from .wicket_break import cues, project_box, same_wicket, tracks


def spread(item):
    xs = [p[0] for p in item["tops"]]
    return max(xs)-min(xs)


class WicketModels:
    def __init__(self, args):
        folder = getattr(args, "model_dir", None)
        cal = getattr(args, "cal_model", None)
        self.path = Path(folder)/"calibration.tflite" if folder else None
        if cal:
            self.path = Path(cal)
        self.ball_path = getattr(args, "ball_model", None)
        if not self.ball_path and self.path:
            self.ball_path = self.path.with_name("best.pt")
        self.device = getattr(args, "device", "auto")
        self.enabled = bool(self.path and self.path.is_file())
        self.contact_available = bool(self.enabled and self.ball_path and Path(self.ball_path).is_file())
        self.stumps = self.ball = None
        self.cache = {}

    def tops(self, index, frame, box):
        """Require multiple stump tops from one end. Bases can be clipped in side views."""
        x, y, w, h = box
        height, width = frame.shape[:2]
        # The calibration model normally cuts off the sides of wide videos.
        left, right = 0, width
        if width > 1.5*height and abs(x+w/2-width/2)+w/2 > .43*height:
            span = round(.9*height)
            left = min(width-span, max(0, x+w//2-span//2))
            right = left+span
        # Retry the same model at wicket scale if the wide view loses the tops.
        # Keep enough context for the ground and the space above the bails.
        regions = [(left, 0, right, height)]
        for factor in (.9, 1.2):
            rw, rh = min(width, round(2*factor*h)), min(height, round(3*factor*h))
            l = min(width-rw, max(0, round(x+(w-rw)/2)))
            t = min(height-rh, max(0, round(y+(h-rh)/2)))
            regions.append((l, t, l+rw, t+rh))
        for region in dict.fromkeys(regions):
            result = self._detect(index, frame, box, region)
            if result:
                result["view"] = "primary" if region == regions[0] else "regional"
                result["region_xyxy"] = list(region)
                return result

    def _detect(self, index, frame, box, region):
        x, y, w, h = box
        left, top, right, bottom = region
        key = index, region
        if key not in self.cache:
            if self.stumps is None:
                self.stumps = StumpMetrology(str(self.path))
            self.cache[key] = self.stumps.detect_keypoints(frame[top:bottom, left:right])
        points, scores = self.cache[key]
        for start in (7, 1):
            matches = []
            for i in range(start, start+6, 2):
                u, v = points[i]
                if scores[i] >= .35 and x-.12*h <= u+left <= x+w+.12*h and abs(v+top-y) <= .18*h:
                    matches.append([round(float(u)+left), round(float(v)+top), round(float(scores[i]), 3)])
            if len(matches) >= 2:
                return dict(frame=index, end="near" if start == 7 else "far", tops=matches)

    def ball_at(self, frame, box):
        x, y, w, h = box
        left, top = max(0, x-h), max(0, y-h//2)
        crop = frame[top:top+2*h, left:left+2*h]
        if self.ball is None:
            self.ball = YoloDetector(str(self.ball_path), InferenceDevice(self.device), "ball")
        boxes = self.ball.predict(crop, imgsz=640, conf=.15, verbose=False)[0].boxes
        candidates = []
        for (u, v, a, b), score in zip(boxes.xywh.cpu().numpy(), boxes.conf.cpu().numpy()):
            if .04*h < min(a,b) and max(a,b) < .22*h:
                candidates.append(dict(x=round(float(u)+left), y=round(float(v)+top),
                                       radius=round(float(a+b)/4), score=round(float(score), 3)))
        if len(candidates) == 1:
            return candidates[0]

    def confirm(self, indices, frames, track, motion):
        """Validate a four-picture track. Never count a prediction as a model sighting."""
        def detect(pos):
            i = indices[pos]
            return self.tops(i, frames[i], track[pos].box)

        prior, current, after = (detect(pos) for pos in (1, 2, 3))
        if current and not track[2].projected:
            points = [p for p in (prior, current, after) if p and p["end"] == current["end"]]
            if len(points) >= 2:
                return dict(keypoints=points, recovered=False)
            return
        # One missed impact is allowed only between verified sightings of the
        # same end. Check a second pre-impact picture to reject a passing pole.
        if not prior or not after or prior["end"] != after["end"]:
            return
        before = detect(0)
        if not before or before["end"] != prior["end"]:
            return
        predicted = project_box(track[1].box, motion[1])
        future = project_box(predicted, motion[2])
        if not same_wicket(predicted, track[2].box) or not same_wicket(future, track[3].box):
            return
        # At least one re-detected shaft must still align with the carried wicket.
        x, y, w, h = future
        if not any(abs(u-x-w/2) <= w/2+.09*h and abs(v-y) <= .12*h
                   for u, v, _ in after["tops"]):
            return
        points = [before, prior, after]
        if current and current["end"] == prior["end"]:
            points.insert(2, current)
        return dict(keypoints=points, recovered=True,
                    predicted_box=predicted, reacquired_on=indices[3])

    def contact(self, indices, frames, track, motion):
        """Require an approaching ball and an independently observed change of spread."""
        _, prev, index, following = indices
        _, prior, current, after = track
        x, y, w, h = prior.box
        points = self.tops(index, frames[index], current.box)
        later = self.tops(following, frames[following], after.box)
        if not later:
            return
        if points:
            if points["end"] != later["end"]:
                return
            evidence = dict(keypoints=[points, later], recovered=False)
            reference_height = current.box[3]
        else:
            evidence = self.confirm(indices, frames, track, motion)
            if not evidence:
                return
            points = evidence["keypoints"][-2]
            reference_height = h
        if spread(later)/after.box[3] - spread(points)/reference_height < .09:
            return
        before = self.ball_at(frames[prev], prior.box)
        target = project_box(prior.box, motion[1])
        ball = self.ball_at(frames[index], target)
        if not before or not ball:
            return
        u, v, a, b = target
        if (abs(before["x"]-x-w/2) <= w/2+before["radius"]
                or abs(ball["x"]-u-a/2) > a/2+ball["radius"]
                or not v <= ball["y"] <= v+b
                or abs((before["y"]-y)/h-(ball["y"]-v)/b) > .6):
            return
        return dict(box=target, cue="ball_contact", ball_model=Path(self.ball_path).name,
                    ball_track=[dict(frame=prev, **before), dict(frame=index, **ball)], **evidence)

    def proposals(self, history, frames, mode, fixed, motion):
        if len(history) < 4:
            return
        self.cache = {k: v for k, v in self.cache.items() if k[0] in frames}
        indices = [i for i, _ in history]
        allow_projection = self.enabled and not fixed and mode in ("auto", "led")
        impact = frames[indices[2]] if allow_projection else None
        for track in tracks(history, motion, impact):
            _, _, current, after = track
            sightings = [dict(frame=i, box=obs.box, light=round(obs.light, 4), projected=obs.projected)
                         for i, obs in zip(indices, track)]
            common = dict(frame=indices[2], confirmed_on=indices[3], track=sightings,
                          camera_motion=[m.round(5).tolist() if m is not None else None for m in motion])
            signals = list(cues(track, mode))
            if signals:
                evidence = self.confirm(indices, frames, track, motion) if self.enabled else {}
                if evidence is not None:
                    for cue in signals:
                        yield dict(box=current.box, cue=cue, **common, **evidence)
            if mode in ("auto", "contact") and self.contact_available and not current.projected:
                _, _, w, h = current.box
                if fixed or after.box[2] >= max(w*1.45, w+.09*h):
                    contact = self.contact(indices, frames, track, motion)
                    if contact:
                        yield dict(**common, **contact)
