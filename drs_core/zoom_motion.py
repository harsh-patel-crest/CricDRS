"""A wider, stabilized pitch search for approximate zoom timing only."""
import cv2
import numpy as np


def pitch_blobs(frames, bases, sizes):
    """Measure compact dark or bright objects in units of apparent wicket height."""
    rows = []
    unit = 64
    for i, frame in enumerate(frames):
        x,y = bases[i]
        size = sizes[i]
        if size < 30 or y+size >= frame.shape[0]:
            continue
        # Search below the wicket where a foreshortened incoming arc can stay
        # outside the tight batting crop. Ignore the crease and the player's feet.
        mat = np.array([[size/unit,0.,x-2*size],[0.,size/unit,y+.65*size]])
        roi = cv2.warpAffine(frame,mat,(4*unit,4*unit),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
        gray = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray,cv2.medianBlur(gray,13))
        n, labels, stats, centres = cv2.connectedComponentsWithStats(np.uint8(diff>32))
        peaks = []
        for j in range(1,n):
            u,v,w,h,area = stats[j]
            if not (3 <= min(w,h) and max(w,h) <= 13 and
                    max(w,h) <= 2*min(w,h) and 12 <= area <= 90 and area >= .48*w*h):
                continue
            patch = diff[v:v+h,u:u+w]
            strength = patch[labels[v:v+h,u:u+w]==j].mean()
            if strength >= 45:
                a,b = centres[j]/unit
                peaks.append((i,a-2,b+.65,strength))
        rows.extend(sorted(peaks,key=lambda r:-r[3])[:10])
    return rows


def swing_window(rows, motion, fps):
    """Require a coherent approach followed by local batting activity.

    No fitted contact or ball position is returned. The result can only cue
    slow motion, even if the ball subsequently disappears.
    """
    chains = []
    for i,x,y,c in sorted(rows):
        point = (i,x,y,c)
        best = [point]
        for path in reversed(chains):
            j,u,v,_ = path[-1]
            dt = (i-j)/fps
            if dt > .105:
                break
            if dt <= 0 or not .45*dt < v-y < 14*dt or abs(x-u) > .045+3*dt:
                continue
            if len(path)>1:
                k,a,b,_ = path[-2]
                ratio = (i-j)/(j-k)
                if np.hypot(x-u-(u-a)*ratio,y-v-(v-b)*ratio) > .055+2.5*dt:
                    continue
            if len(path)+1 > len(best):
                best = path+[point]
        chains.append(best)

    windows = []
    for path in chains:
        last,x,y,_ = path[-1]
        first,_,start,_ = path[0]
        if (len(path)<5 or start-y < .42 or (last-first)/fps < .12 or
                abs(x)>1.4 or y>2.7 or last+2 >= len(motion)):
            continue
        # A sustained movement near the pads must follow the partial flight.
        lo = last+1
        hi = min(len(motion),last+1+round(.4*fps))
        local = np.asarray(motion[lo:hi])
        if len(local)<2 or np.count_nonzero(local>.025)<2:
            continue
        active = np.flatnonzero(local >= max(.025,.72*local.max()))
        if len(active)<2:
            continue
        windows.append((len(path),lo+int(active[0])))
    if not windows:
        return None
    support,frame = max(windows)
    if any(n>=support-1 and abs(f-frame)>.18*fps for n,f in windows):
        return None
    return frame,"approximate swing after partial approach (no contact measurement)"

