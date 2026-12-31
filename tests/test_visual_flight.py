"""Tests for independent 2D visual bounce detection and bidirectional tracking."""
from __future__ import annotations

import json
import math
import os
import re
import zipfile

import numpy as np
import pytest

from drs_core.visual_flight import visual_flight


def _pt(frame: int, u: float, v: float, conf: float = 0.75, source: str = "pass1", sigma: float = 2.0) -> dict:
    return {
        "frame": frame,
        "u": float(u),
        "v": float(v),
        "conf": float(conf),
        "source": source,
        "sigma": float(sigma),
    }


def _uniform_timing(n_frames: int, fps: float = 30.0) -> dict:
    return {
        "t_true": np.arange(n_frames, dtype=float) / fps,
        "is_dup": np.zeros(n_frames, dtype=bool),
    }


def _add(cands: dict[int, list[dict]], p: dict) -> dict:
    cands.setdefault(p["frame"], []).append(p)
    return p


def test_clean_bounce_returns_original_dicts_and_bounce_frame():
    n, fps = 90, 30.0
    timing = _uniform_timing(n, fps)
    cands: dict[int, list[dict]] = {}

    expected_inc = []
    for k, f in enumerate(range(20, 34)):
        t = k / fps
        u = 300.0 + 140.0 * t
        v = 450.0 + 420.0 * t + 320.0 * t * t
        expected_inc.append(_add(cands, _pt(f, u, v, conf=0.8)))

    bf = 33
    ub, vb = expected_inc[-1]["u"], expected_inc[-1]["v"]
    expected_out = []
    for k, f in enumerate(range(34, 42), start=1):
        t = k / fps
        u = ub + 135.0 * t
        v = vb - 440.0 * t + 260.0 * t * t
        expected_out.append(_add(cands, _pt(f, u, v, conf=0.7)))

    res = visual_flight(cands, timing)
    assert res["bounce_frame"] == bf
    assert len(res["incoming"]) == len(expected_inc)
    assert len(res["outgoing"]) == len(expected_out)
    assert all(a is b for a, b in zip(res["incoming"], expected_inc))
    assert all(a is b for a, b in zip(res["outgoing"], expected_out))


def test_rejects_static_and_disconnected_distractors():
    n, fps = 100, 30.0
    timing = _uniform_timing(n, fps)
    cands: dict[int, list[dict]] = {}

    # Persistent static distractor across 40 frames (high confidence!).
    for f in range(10, 50):
        _add(cands, _pt(f, 480.0 + (f % 2) * 0.8, 540.0 + (f % 3) * 0.5, conf=0.95))

    # Disconnected rising distractor far away from the bounce.
    for k, f in enumerate(range(35, 45)):
        _add(cands, _pt(f, 120.0 + 3.0 * k, 700.0 - 14.0 * k, conf=0.95))

    # Horizontal crossing distractor right after bounce.
    for k, f in enumerate(range(36, 46)):
        _add(cands, _pt(f, 360.0 + 28.0 * k, 620.0, conf=0.9))

    # True delivery and bounce.
    true_inc = []
    for k, f in enumerate(range(20, 34)):
        t = k / fps
        u = 310.0 + 110.0 * t
        v = 460.0 + 400.0 * t + 260.0 * t * t
        true_inc.append(_add(cands, _pt(f, u, v, conf=0.72)))

    ub, vb = true_inc[-1]["u"], true_inc[-1]["v"]
    true_out = []
    for k, f in enumerate(range(34, 41), start=1):
        t = k / fps
        u = ub + 105.0 * t
        v = vb - 390.0 * t + 200.0 * t * t
        true_out.append(_add(cands, _pt(f, u, v, conf=0.65)))

    res = visual_flight(cands, timing)
    assert res["bounce_frame"] == 33
    assert [p["frame"] for p in res["incoming"]] == [p["frame"] for p in true_inc]
    assert [p["frame"] for p in res["outgoing"]] == [p["frame"] for p in true_out]
    for p in res["incoming"] + res["outgoing"]:
        assert any(p is orig for orig in cands[p["frame"]])


def test_bridges_short_gaps_without_inventing_points():
    n, fps = 80, 30.0
    timing = _uniform_timing(n, fps)
    cands: dict[int, list[dict]] = {}

    drop_inc = {25, 29}
    drop_out = {35, 36}
    inc_frames = []
    for k, f in enumerate(range(20, 34)):
        t = k / fps
        u = 340.0 + 90.0 * t
        v = 470.0 + 380.0 * t + 280.0 * t * t
        if f not in drop_inc:
            _add(cands, _pt(f, u, v, conf=0.75))
            inc_frames.append(f)
        if f == 33:
            ub, vb = u, v

    out_frames = []
    for k, f in enumerate(range(34, 42), start=1):
        if f in drop_out:
            continue
        t = k / fps
        u = ub + 85.0 * t
        v = vb - 400.0 * t + 220.0 * t * t
        _add(cands, _pt(f, u, v, conf=0.7))
        out_frames.append(f)

    res = visual_flight(cands, timing)
    assert res["bounce_frame"] == 33
    sel_frames = {p["frame"] for p in res["incoming"] + res["outgoing"]}
    assert sel_frames.isdisjoint(drop_inc | drop_out)
    assert [p["frame"] for p in res["incoming"]] == inc_frames
    assert [p["frame"] for p in res["outgoing"]] == out_frames


def test_supports_credible_one_and_two_post_observations():
    n, fps = 80, 30.0
    timing = _uniform_timing(n, fps)

    def make_base():
        c: dict[int, list[dict]] = {}
        last = None
        for k, f in enumerate(range(20, 32)):
            t = k / fps
            u = 320.0 + 180.0 * t
            v = 500.0 + 380.0 * t + 260.0 * t * t
            last = _add(c, _pt(f, u, v, conf=0.75))
        return c, last

    # 2 credible post-bounce points
    c2, b2 = make_base()
    p1 = _add(c2, _pt(32, b2["u"] + 6.0, b2["v"] - 14.0, conf=0.68))
    p2 = _add(c2, _pt(33, b2["u"] + 12.0, b2["v"] - 29.0, conf=0.71))
    res2 = visual_flight(c2, timing)
    assert res2["bounce_frame"] == 31
    assert res2["outgoing"] == [p1, p2]
    assert res2["outgoing"][0] is p1 and res2["outgoing"][1] is p2

    # 1 credible post-bounce point
    c1, b1 = make_base()
    q1 = _add(c1, _pt(32, b1["u"] + 6.0, b1["v"] - 14.0, conf=0.62))
    res1 = visual_flight(c1, timing)
    assert res1["bounce_frame"] == 31
    assert res1["outgoing"] == [q1]
    assert res1["outgoing"][0] is q1

    # Single low-conf or disconnected post point must NOT be accepted.
    c_bad, b_bad = make_base()
    _add(c_bad, _pt(32, b_bad["u"] + 6.0, b_bad["v"] - 14.0, conf=0.08))
    _add(c_bad, _pt(33, b_bad["u"] + 90.0, b_bad["v"] - 30.0, conf=0.9))
    res_bad = visual_flight(c_bad, timing)
    assert res_bad["bounce_frame"] is None
    assert res_bad["outgoing"] == []
    assert len(res_bad["incoming"]) == 12


def test_respects_duplicate_frames_and_variable_cadence():
    # 1:2 exposure cadence with duplicate frames marked is_dup=True.
    t_true = []
    is_dup = []
    t = 0.0
    for i in range(60):
        t_true.append(t)
        if i % 3 == 2:
            is_dup.append(True)
            t += 0.0
        else:
            is_dup.append(False)
            t += 1.0 / 30.0
    timing = {"t_true": np.array(t_true, dtype=float), "is_dup": np.array(is_dup, dtype=bool)}

    cands: dict[int, list[dict]] = {}
    non_dup_inc = [i for i in range(6, 26) if not is_dup[i]]
    t0 = t_true[non_dup_inc[0]]
    for i in non_dup_inc:
        dt = t_true[i] - t0
        _add(cands, _pt(i, 330.0 + 120.0 * dt, 450.0 + 400.0 * dt + 220.0 * dt * dt, conf=0.8))
    # Inject a poisoned point on a duplicate frame; it must be ignored.
    for i in range(6, 36):
        if is_dup[i]:
            _add(cands, _pt(i, 330.0, 900.0, conf=0.99))

    bf = non_dup_inc[-1]
    tb = t_true[bf]
    ub, vb = cands[bf][0]["u"], cands[bf][0]["v"]
    non_dup_out = [i for i in range(bf + 1, bf + 12) if not is_dup[i]]
    for i in non_dup_out:
        dt = t_true[i] - tb
        _add(cands, _pt(i, ub + 115.0 * dt, vb - 420.0 * dt + 200.0 * dt * dt, conf=0.75))

    res = visual_flight(cands, timing)
    assert res["bounce_frame"] == bf
    assert all(not is_dup[p["frame"]] for p in res["incoming"] + res["outgoing"])
    assert [p["frame"] for p in res["incoming"]] == non_dup_inc
    assert [p["frame"] for p in res["outgoing"]] == non_dup_out


def test_empty_and_descending_only_cases():
    timing = _uniform_timing(40)
    assert visual_flight({}, timing) == {"incoming": [], "outgoing": [], "bounce_frame": None}

    cands: dict[int, list[dict]] = {}
    for f in range(5, 17):
        _add(cands, _pt(f, 320.0 + 2.0 * f, 420.0 + 12.0 * f, conf=0.8))
    res = visual_flight(cands, timing)
    assert len(res["incoming"]) == 12
    assert res["outgoing"] == []
    assert res["bounce_frame"] is None


def test_real_pass1_zip_if_available():
    archive = os.environ.get("CRICDRS_PASS1_ARCHIVE")
    if not archive:
        pytest.skip("Set CRICDRS_PASS1_ARCHIVE to a benchmark return ZIP")

    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        meta = {}
        for k, v in manifest.items():
            m = re.search(r"(\d+)\.mp4", k)
            if m:
                meta[int(m.group(1))] = (v["frames"], v["fps"])

        # Spot-check real pass1.json clips with clear bounces and full original dict identity.
        for clip, min_inc, min_out in [(1, 12, 6), (2, 10, 5), (5, 10, 5), (20, 10, 6), (25, 12, 7)]:
            p1 = json.loads(z.read(f"results/clip_{clip:02d}/26x/pass1.json"))
            n_frames, fps = meta[clip]
            cands = {
                int(fk): [_pt(int(fk), p[0], p[1], p[2], source="pass1", sigma=2.0) for p in pts]
                for fk, pts in p1.items()
            }
            timing = _uniform_timing(n_frames, fps)
            res = visual_flight(cands, timing)
            assert res["bounce_frame"] is not None, f"clip {clip} missing bounce"
            assert len(res["incoming"]) >= min_inc
            assert len(res["outgoing"]) >= min_out
            assert all(res["incoming"][i]["frame"] < res["incoming"][i + 1]["frame"] for i in range(len(res["incoming"]) - 1))
            assert all(res["outgoing"][i]["frame"] < res["outgoing"][i + 1]["frame"] for i in range(len(res["outgoing"]) - 1))
            assert res["incoming"][-1]["frame"] == res["bounce_frame"]
            assert res["outgoing"][0]["frame"] > res["bounce_frame"]
            for p in res["incoming"] + res["outgoing"]:
                assert any(p is orig for orig in cands[p["frame"]])
                assert math.isfinite(p["u"]) and math.isfinite(p["v"])
