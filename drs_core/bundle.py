"""Replay input checks shared by the command line and regression tests."""
import hashlib
import json

from .physics_drs import tracking_issues


DEMO_DIGESTS = {
    "45d1f9ae3528bf5992b9a8230d9e14a5bc7384e6dfc0de5d4be343f360a712c6",
    "9dcd18fdf33f093f7faa814497bc72323db717bf42f5f7bbbcda6ca3a1957a86",
}


def video_digest(path):
    sha = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def check_bundle(data, video):
    if data.get("tracking_status") == "estimated":
        raise ValueError("Estimated trail only. No validated DRS replay exists.")
    if data.get("tracking_status") == "unavailable" or not data.get("drs"):
        raise ValueError("Tracking unavailable. " + data.get("reason", "Reanalyze the delivery."))
    cal = data["calibration"]
    drs = data["drs"]
    if "rvecs" not in cal or "tvecs" not in cal:
        raise ValueError("Missing camera poses. Reanalyze this video.")
    if not 0 <= drs["impact_frame"] < min(len(cal["rvecs"]), len(cal["tvecs"])):
        raise ValueError("No pose at impact.")
    if data.get("video_sha256") and video_digest(video) != data["video_sha256"]:
        raise ValueError("This video differs from the analyzed file (SHA-256 mismatch).")
    if data.get("review"):
        # Only the two shipped demonstrations may skip automatic evidence checks.
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(canonical).hexdigest() in DEMO_DIGESTS:
            return
        raise ValueError("Unrecognized review. Use an automatic bundle or a supplied demo.")
    issues = tracking_issues(drs, cal)
    if issues:
        raise ValueError("Tracking unavailable. " + " | ".join(issues))
