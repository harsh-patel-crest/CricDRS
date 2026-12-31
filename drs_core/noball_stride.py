"""Locate a delivery stride independently of the shoe or the verdict."""
import numpy as np


def _arc(path, j, wrist, fps, rear):
    p = path[j]
    foot = 25-wrist
    back = 31-foot
    r = p.size
    if p.points[wrist,2] < .55 or p.points[wrist-4,2] < .5:
        return None
    def rise(q):
        return (q.points[wrist-4,1]-q.points[wrist,1])/q.size
    peak = rise(p)
    # In a cropped or foreshortened arm arc the elbow can still be seen
    # rising with the wrist. This fallback can only locate a preview.
    short = peak < .90
    elbow = wrist-2
    if short and (peak < .60 or min(p.points[[wrist,elbow],2]) < .75
                  or p.points[wrist-4,1]-p.points[elbow,1] < .28*r):
        return None

    # Use source time, even when the stream contains held exposures.
    before = [q for q in path[:j] if p.index-q.index <= (.4 if short else .26)*fps]
    after = [q for q in path[j+1:] if q.index-p.index <= .24*fps]
    if len(before)<3 or len(after)<2:
        return None
    if not all(any(q.points[wrist,2]>.38 and rise(q)<peak-.48 for q in seq)
               for seq in (before,after)):
        return None
    def legs(q):
        return min(q.points[15:,2]) >= .55
    def lift(q):
        return (q.points[foot,1]-q.points[back,1])/q.size

    # Distinguish the delivery arm from the earlier guide-arm lift. During
    # follow-through the foot on the bowling-arm side rises above its mate.
    follow = [lift(q) for q in after if legs(q)]
    approach = [lift(q) for q in before if legs(q)]
    if len(follow)<2 or len(approach)<3 or min(approach)>.06:
        return None
    if short:
        # A later, higher extension of the same arm can expose a false
        # peak in the run-up, even when the clip ends before release.
        if any(q.points[wrist,2]>.7 and rise(q)>peak+.30
               for q in path[j+1:] if q.index-p.index<=.42*fps):
            return None
        if not all(any(q.points[elbow,2]>.55 and q.points[elbow,1]>q.points[wrist-4,1]
                       for q in seq) for seq in (before,after)):
            return None
        # An earlier guide-arm lift corroborates a small leg separation
        # when the bowler is directly in line with the camera.
        guide = 19-wrist
        lead = any(q.points[guide,2]>.7 and
                   q.points[guide-4,1]-q.points[guide,1]>.72*q.size
                   for q in path[:j] if .16*fps<=p.index-q.index<=.48*fps)
        # A follow-through step can also produce a large final separation.
        # Without a guide arm, require a clear *preceding* lift as well.
        if sorted(follow)[-2]<.13 or (not lead and
                (min(approach)>-.30 or max(follow)-min(approach)<.65)):
            return None
    elif sorted(follow)[-2]<.23 or max(follow)-min(approach)<(.44 if rear else .52):
        return None
    if max(np.linalg.norm(q.points[back,:2]-p.points[back,:2])
           for q in after if legs(q)) < (.17 if short else .24)*r:
        return None
    # Search roughly one delivery step before the overhead arc. Use a
    # support-leg transition when ankles are distinct, otherwise retain the
    # timing prior and expose the uncertainty to the replay.
    window = [q for q in before if .035*fps <= p.index-q.index <= (.28 if short else .17)*fps and legs(q)]
    if len(window)<2:
        return None
    anchor = p.index-.10*fps
    pivot = min(window,key=lambda q:abs(q.index-anchor))
    cue = "elbow_wrist_arc" if short else "wrist_arc"
    if short and min(approach)<-.4:
        # A prolonged action can transfer weight well ahead of the wrist
        # peak. Seek the first sustained reversal of ankle heights.
        for i,(a,b) in enumerate(zip(window,window[1:])):
            if lift(a)<.1<=lift(b) and any(lift(c)>=.1 for c in window[i+2:i+4]):
                pivot = b
                break
    for a,b in zip(window,window[1:]):
        if not short and lift(a)<-.18 and lift(b)>=-.18 and lift(b)>lift(a)+.05:
            pivot = b
            cue = "ankle_transition"
            break
    first,last = window[0].index,window[-1].index
    local = [q for q in window if abs(q.index-pivot.index)<=max(1,.05*fps)]
    ankle = np.median([q.points[foot,:2] for q in local],axis=0)
    if rear:
        view = rear["by_frame"].get(pivot.index)
        if not view or view["segment"] != rear["by_frame"].get(p.index,{}).get("segment"):
            return None
        x,y = view["origin"]
        if abs(ankle[1]-y-view["slope"]*(ankle[0]-x))>1.05*pivot.size:
            return None
    elif max(abs(q.points[15,0]-q.points[16,0])/q.size for q in window)>1.30:
        return None
    score = float(peak+.25*min(1.,max(follow))+.25*p.points[wrist,2]-.35*short)
    return score,dict(window=[first,last], candidate_frame=pivot.index,
                      wrist_peak_frame=p.index, bowling_arm="right" if wrist==10 else "left",
                      front_foot="left" if foot==15 else "right", cue=cue,
                      ankle=ankle.tolist(), torso_px=pivot.size)


def find_stride(people, fps, rear=None):
    """Return a review interval only. Never infer shoe contact from pose."""
    candidates = []
    for path in people:
        arcs = []
        for j in range(3,len(path)-2):
            for wrist in (9,10):
                arc = _arc(path,j,wrist,fps,rear)
                if arc is not None:
                    arcs.append(arc)
        if not arcs:
            continue
        # A shortened arc must not replace an independently supported full
        # release. A second arm swing often occurs during follow-through.
        full = [item for item in arcs if item[1]["cue"]!="elbow_wrist_arc"]
        if full:
            # A second apparent peak during the follow-through can result
            # from the torso foreshortening. Prefer the initial transfer.
            transfer = [a for a in full if a[1]["cue"]=="ankle_transition"]
            arcs = [a for a in full if not any(
                b["bowling_arm"]==a[1]["bowling_arm"] and
                .16*fps < a[1]["wrist_peak_frame"]-b["wrist_peak_frame"] <= .34*fps
                and a[1]["cue"]=="wrist_arc" for _,b in transfer)]
        else:
            arcs = [item for item in arcs if not any(
                0 < item[1]["wrist_peak_frame"]-a["wrist_peak_frame"] <= .32*fps
                and a["bowling_arm"]!=item[1]["bowling_arm"] for _,a in arcs)]
        score,best = max(arcs,key=lambda item:item[0])
        for strength,other in arcs:
            if (abs(best["wrist_peak_frame"]-other["wrist_peak_frame"])>.32*fps or
                    (strength>=score-.15 and other["bowling_arm"]!=best["bowling_arm"])):
                return None
        candidates.append(best)
    return candidates[0] if len(candidates)==1 else None
