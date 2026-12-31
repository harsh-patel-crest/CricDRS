"""Separate stills for assisted review. Do not alter the LBW replay frames."""
import cv2
import numpy as np

from .metrology import STUMP_HEIGHT


def _project(cal, frame, points):
    pixels = cv2.projectPoints(np.asarray(points, float), cal["rvecs"][frame],
                              cal["tvecs"][frame], cal["K"], cal["dist"])[0]
    return np.rint(pixels.reshape(-1, 2)).astype(int)


def _crop(image, centre, width, size):
    scale = size[0] / width
    offset = np.array(size) / 2 - centre * scale
    return cv2.warpAffine(image, np.column_stack((np.eye(2) * scale, offset)), size)


def _caption(image, text, xy, size=.65, color=(238, 242, 244)):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)


def _wide(frames, cal, evidence, review):
    point = review.get("passage") or evidence["passage"]
    i = point["frame"]
    x, y, z = point["xyz_m"]
    guide = review["guide_m"]
    sign = review.get("leg_sign")
    protected = review.get("protected_m")
    head = review["height"]["head_m"]
    recovery = review.get("image_track")
    def pixels(coords):
        pts = _project(cal, recovery["anchor"] if recovery else i, coords)
        if recovery:
            pts = np.column_stack((pts,np.ones(len(pts)))) @ np.array(recovery["transform"]).T
        return pts
    mid = max(1., z/2, (head or 0)/2)
    centre, left, right, marker = pixels([(0,y,mid),(-1.7,y,mid),(1.7,y,mid),(x,y,z)])
    width = max(1, np.linalg.norm(right-left)*max(1.,review["effective_guide_m"]/1.42), 2.4*abs(marker[0]-centre[0]),
                3.35*abs(marker[1]-centre[1]), mid*1.05*np.linalg.norm(right-left))
    image = _crop(frames[i], centre, width, (960,660))
    def local(p):
        return tuple(np.rint((p-centre)*960/width+[480,330]).astype(int))
    def draw(a, b, color, label):
        first, second = map(local, pixels([a,b]))
        cv2.line(image, first, second, color, 2, cv2.LINE_AA)
        px = min(790,max(6,second[0]-48))
        py = min(630,max(24,second[1]-7))
        cv2.rectangle(image,(px-4,py-18),(px+120,py+5),(31,25,17),-1)
        _caption(image,label,(px,py),.46,color)
    for direction in (-1,1):
        leg = sign == direction and protected is not None
        line = direction*(protected if leg else guide)
        if abs(line) < 3:
            draw((line,y,0),(line,y,1.95),(70,209,255),
                 "LEG  0.305m" if leg else f"REF  {guide:.2f}m")
    adjusted = review["effective_guide_m"]
    fixed = review.get("fixed_guide_m", guide)
    if review["side"] != "unknown" and adjusted > fixed+1e-6:
        reach = np.sign(x)*adjusted
        draw((reach,y,0),(reach,y,1.55),(255,183,94),f"ADJ {adjusted:.2f}m")
        cv2.rectangle(image,(0,606),(960,660),(31,25,17),-1)
        for start,label,value,key,color in ((20,"Fixed",fixed,"fixed_gap_m",(70,209,255)),
                                             (490,"Adjusted",adjusted,"adjusted_gap_m",(255,183,94))):
            _caption(image,f"{label} {100*value:.1f} cm   /   gap {100*review[key]:+.1f} cm",
                     (start,640),.62,color)
    if head:
        draw((-1.4,y,head),(1.4,y,head),(245,200,80),f"HEAD  {head:.2f}m")
    for name, label, color, level in (("release_legs_m","Release",(244,181,96),.115),
                                      ("crossing_legs_m","Crease",(192,232,86),.02)):
        span = review.get(name)
        if span:
            a,b = map(local,pixels([(pos,y,level) for pos in span]))
            cv2.line(image,a,b,color,5,cv2.LINE_AA)
            loc = (max(5,a[0]-90),a[1]+3)
            cv2.putText(image,label,loc,cv2.FONT_HERSHEY_SIMPLEX,.45,(31,25,17),4,cv2.LINE_AA)
            _caption(image,label,loc,.45,color)
    if recovery:
        marker = np.array(recovery["pixel"])
    cv2.circle(image,local(marker),17,(163,255,64),2,cv2.LINE_AA)
    basis = "Possible full toss" if review.get("full_toss") else "Image estimate" if recovery else "Tracked"
    note = (f"F{i}   |   {basis}   |   X {x:+.2f} m   |   Height {z:.2f} m   |   "
            f"{review.get('type',review['side']).upper()}   |   {review['profile'].upper()}")
    return image, note


def _bowled(frames, cal, evidence, review):
    wicket = evidence["wicket"]
    i = review["frame"]
    length = cal["pitch_length_m"]
    before = min(wicket["detector_frames"])
    after = wicket["confirmation_frame"]
    tiles = []
    for frame in (before, i, after):
        base, top = _project(cal, frame, [(0, length, 0), (0, length, STUMP_HEIGHT)])
        tile = _crop(frames[frame], (base + top) / 2,
                     max(1, np.linalg.norm(top - base)), (320, 460))
        cv2.rectangle(tile, (0, 0), (92, 36), (31, 25, 17), -1)
        _caption(tile, f"F{frame}", (12, 26))
        tiles.append(tile)
    return np.hstack(tiles), "Stump movement near arrival   |   Check the cause and whether the wicket was fairly broken"


def save_review_images(extra, frames, cal, directory, prefix):
    for name, review in extra.get("reviews", {}).items():
        if "frame" not in review:
            continue
        render = _wide if name == "wide" else _bowled
        try:
            image, note = render(frames, cal, extra["delivery_evidence"], review)
        except (KeyError, IndexError, TypeError, ValueError, cv2.error, ArithmeticError) as exc:
            if name != "wide":
                raise
            review["image_error"] = str(exc)
            continue
        card = cv2.copyMakeBorder(image, 70, 54, 0, 0, cv2.BORDER_CONSTANT, value=(31, 25, 17))
        _caption(card, f"CRICDRS   /   {name.upper()}", (20, 44), .85)
        _caption(card, review["decision"] or review["status"].upper(), (680, 44), .85, (70, 209, 255))
        _caption(card, note, (18, len(card) - 20), .53)
        path = directory / f"{prefix}_{name}.png"
        try:
            path.write_bytes(cv2.imencode(".png", card)[1].tobytes())
        except (OSError, cv2.error) as exc:
            review["image_error"] = str(exc)
            print(f"Could not save {path} ({exc})")
        else:
            review["image"] = str(path)
