#!/usr/bin/env python
"""Pose-derived turn extent, computed next to the annotated turn window (user decision 2026-09-10:
keep both definitions).

RULE (declared before any extent scalar was computed):
  * signed heading velocity v = shoulder heading velocity x direction of the turn (sign of the net
    shoulder rotation over the annotated window), so v > 0 means "turning in the turn's direction";
  * anchor = frame of maximum v inside the annotated window;
  * extent = maximal interval around the anchor in which v >= max(0.25 * v[anchor], 15 deg/s),
    tolerating interruptions of up to TOL_FRAMES (1 s) below the threshold;
  * hard caps: not more than CAP_S (5 s) beyond either annotated edge, and never into an annotated
    sitting, sit-to-stand or stand-to-sit phase (walking, standing and unlabelled frames may be entered).
Scalars on both windows: duration, total shoulder rotation (signed in the turn direction), peak heading
velocity, time to 170 deg of rotation from the window start, maximum forward lean.

Writes manuscript_tex/tables/turn_extent.json for the manuscript setting (side-view pose, IMU vertical; the
default since 2026-09-21). Other settings write a suffixed file: --view adt -> turn_extent_adt.json,
--vertical calibration -> turn_extent_calibration.json, both -> turn_extent_adt_calibration.json (the
vertical follows extract_transitions.py). Run with the silvertraj python.
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = "/path/to/project"
XG = os.path.join(ROOT, "XG_hotasTUG")
TA = os.path.join(XG, "transition_align_work")
sys.path.insert(0, TA)
import biomarkers as bm          # noqa: E402
import events as ev              # noqa: E402
import extract_transitions as ex  # noqa: E402  (roster, pose paths, calibration)

OUT = os.path.join(XG, "manuscript_tex", "tables", "turn_extent.json")
FPS = 30.0
REL_THR, ABS_THR = 0.25, 15.0      # fraction of peak heading velocity; floor in deg/s
TOL_FRAMES = 30                    # 1 s interruption allowed
CAP_S = 5.0                        # max extension beyond the annotated edges
TURN_PHASES = ("turnSpot", "turn01TUG", "turn02TUG")
BLOCKING = {"sitting01", "sitting02", "sitting03",
            "stand2sit01", "stand2sit02", "stand2sitTUG",
            "sit2stand01", "sit2standTUG", "Fsit2stand02"}


def all_phases(row, header):
    """[(name, start, stop_exclusive)] by adjacency pairing of *_start / *_stop columns."""
    cols = [h for h in header if h.endswith("_start") or h.endswith("_stop")]
    out = []
    for i in range(0, len(cols) - 1, 2):
        a, b = cols[i], cols[i + 1]
        assert a.endswith("_start") and b.endswith("_stop"), (a, b)
        try:
            s, e = float(row[a]), float(row[b])
        except (TypeError, ValueError):
            continue
        if s > 0 and e > s:
            out.append((a[:-len("_start")], int(s), int(e)))
    return out


def grow(v, anchor, thr, lo, hi):
    """Maximal [s, e) around anchor with v >= thr, tolerating TOL_FRAMES below thr, within [lo, hi)."""
    s = anchor
    i, last = anchor, anchor
    while i - 1 >= lo:
        i -= 1
        if np.isfinite(v[i]) and v[i] >= thr:
            last = i
        elif last - i > TOL_FRAMES:
            break
    s = last
    i, last = anchor, anchor
    while i + 1 < hi:
        i += 1
        if np.isfinite(v[i]) and v[i] >= thr:
            last = i
        elif i - last > TOL_FRAMES:
            break
    e = last + 1
    return s, e


def scalars(heading, v, lean, s, e, direction):
    rot = (heading[s:e] - heading[s]) * direction
    tt = np.flatnonzero(rot >= 170.0)
    return {"start_f": int(s), "end_f": int(e), "duration_s": (e - s) / FPS,
            "total_rot_deg": float(rot[-1]) if len(rot) else float("nan"),
            "peak_headvel": float(np.nanmax(v[s:e])),
            "time_to_170_s": float(tt[0] / FPS) if tt.size else None,
            "max_leanAP": float(np.nanmax(lean[s:e]))}


def main():
    gt_h, header_h = ev.read_gt_csv(ex.GT_CSV_HEALTHY, ("Date", "subject###"))
    gt_s, header_s = ev.read_gt_csv(ex.GT_CSV_STROKE, ("subject###",))
    roster = ex.build_roster(gt_h, gt_s)
    calib = json.load(open(ex.CALIB))
    records, capped = [], {"edge": 0, "phase": 0}
    for key, cohort, pose_f, row, _, sess in roster:
        if row is None:
            continue
        pose = np.load(pose_f).astype(np.float64)
        T = len(pose)
        wu, _ = ex.world_up_for(calib, pose_f, sess if cohort == "healthy" else None)
        if wu is None:
            wu = (pose[:, bm.NECK] - pose[:, bm.PELVIS]).mean(0)
        sig = bm.compute_signals(pose, bm.unit_vector(wu), FPS)
        heading, headvel, lean = sig["_shoulder_head_deg"], sig["shoulder_headvel"], sig["leanAP"]
        phases = all_phases(row, header_h if cohort == "healthy" else header_s)
        blocks = [(s, min(e, T)) for n, s, e in phases if n in BLOCKING and s < T]
        for name, a, b in phases:
            if name not in TURN_PHASES or a >= T:
                continue
            b = min(b, T)
            if b - a < 5:
                continue
            direction = 1.0 if (heading[b - 1] - heading[a]) >= 0 else -1.0
            v = headvel * direction
            seg = v[a:b]
            if not np.isfinite(seg).any():
                continue
            anchor = a + int(np.nanargmax(seg))
            thr = max(REL_THR * v[anchor], ABS_THR)
            lo = max(0, a - int(CAP_S * FPS))
            hi = min(T, b + int(CAP_S * FPS))
            for bs, be in blocks:                       # never enter a sitting / transition phase
                if be <= anchor:
                    lo = max(lo, be)
                if bs >= anchor:
                    hi = min(hi, bs)
            s, e = grow(v, anchor, thr, lo, hi)
            if s == lo or e == hi:
                capped["edge" if (s == a - int(CAP_S * FPS) or e == b + int(CAP_S * FPS)) else "phase"] += 1
            records.append({"subject": key, "cohort": cohort, "phase": name,
                            "direction": direction, "anchor_f": int(anchor), "thr_deg_s": float(thr),
                            "annotated": scalars(heading, v, lean, a, b, direction),
                            "extent": scalars(heading, v, lean, s, e, direction),
                            "hit_cap": bool(s == lo or e == hi)})
    json.dump({"rule": {"rel_thr": REL_THR, "abs_thr_deg_s": ABS_THR, "tol_frames": TOL_FRAMES,
                        "cap_s": CAP_S, "blocking_phases": sorted(BLOCKING)},
               "pose_view": ex.POSE_VIEW, "vertical": ex.VERTICAL,
               "records": records}, open(OUT, "w"), indent=1)
    print(f"{len(records)} turn phases; extents hitting a cap: {capped}")
    for ph in TURN_PHASES:
        for coh in ("healthy", "stroke"):
            rs = [r for r in records if r["phase"] == ph and r["cohort"] == coh]
            ann = np.median([r["annotated"]["total_rot_deg"] for r in rs])
            ext = np.median([r["extent"]["total_rot_deg"] for r in rs])
            da = np.median([r["annotated"]["duration_s"] for r in rs])
            de = np.median([r["extent"]["duration_s"] for r in rs])
            print(f"  {ph:10s} {coh:7s} n={len(rs):2d}  rotation median annotated {ann:6.1f} -> extent {ext:6.1f} deg"
                  f" | duration {da:4.2f} -> {de:4.2f} s")


if __name__ == "__main__":
    view = sys.argv[sys.argv.index("--view") + 1] if "--view" in sys.argv else "chd"
    vertical = sys.argv[sys.argv.index("--vertical") + 1] if "--vertical" in sys.argv else "imu"
    ex.set_view(view)
    ex.set_vertical(vertical)
    sfx = ("" if view == "chd" else f"_{view}") + ("" if vertical == "imu" else f"_{vertical}")
    OUT = OUT.replace(".json", f"{sfx}.json")
    print(f"view {ex.POSE_VIEW}, vertical {ex.VERTICAL} -> {OUT}")
    main()
